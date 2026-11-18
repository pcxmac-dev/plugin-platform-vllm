"""A vLLM server: its settings, how it is started, how it is recognised, and what leaves this machine
(plugin-platform-vllm 0.1.0).

One server serves one model, named when it starts (vLLM's own rule: "The server currently hosts one model at a
time"), so a local instance's settings are its model, the name it answers to, its share of the GPU's memory, its
context length and its tool call parser. It is started

    <vllm> serve <model> --host 127.0.0.1 --port <port> --served-model-name <name> --gpu-memory-utilization 0.85
           [--max-model-len N] [--enable-auto-tool-choice --tool-call-parser P] --disable-fastapi-docs

always with a host (vLLM's own default is every interface), 0.0.0.0 only when the instance is shared (asked twice,
with its key), offline (HF_HUB_OFFLINE=1: a start never downloads; its model is downloaded on the Models tab first),
with its usage statistics off (VLLM_NO_USAGE_STATS, DO_NOT_TRACK and VLLM_DO_NOT_TRACK set to "1", the only value that
counts, and a do_not_track file in its configuration folder), its caches and configuration in the plugin's own
folder, and its key by environment alone (VLLM_API_KEY), never on its command line. Never --api-key, --hf-token,
--trust-remote-code, --enable-log-requests or VLLM_SERVER_DEV_MODE. What the platform's environment holds of vLLM's,
the Hub's, Transformers' and Python's own variables is taken out first, with every pair of Liminal's."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

from liminal_libs import mounts
from liminal_libs.machines import children
from liminal_libs.machines.ai import Refusal, Setting
from liminal_libs.machines.endpoint import EndpointError
from liminal_libs.machines.modelserver import Seen
from liminal_libs.machines.world import size_words

from . import release

SHARE = 85  # the GPU memory share a server takes by default, in percent (vLLM's own is 92: the card is shared here)
SHARE_RANGE = (10, 98)
CONTEXT_RANGE = (1024, 1_048_576)
LOOPBACK, EVERY = "127.0.0.1", "0.0.0.0"
# taken out of the platform's environment for a server (every pair of Liminal's besides, by the base)
DROP = ("VLLM_*", "HF_*", "HUGGINGFACE_*", "HUGGING_FACE_HUB_TOKEN", "TRANSFORMERS_*", "PYTHON*")
KEY_VARIABLE = "VLLM_API_KEY"
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")  # a Hub repository: org/name
SERVED = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")  # the name it answers to: no slash, no space
PARSER = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")  # a tool call parser's name (hermes, llama3_json, granite-20b-fc)
NOT_YET = ("it runs but does not answer yet: vLLM loads and compiles its model before it serves, minutes on a first "
           "start. Log shows where it is.")
DIED = "its engine has died"


def repository(text) -> str:
    """A Hub repository's name as typed, checked: `org/name`, each part letters, digits, . _ -, never .. or --
    (the Hub's own rule). Refusal in words otherwise."""
    said = " ".join(str(text or "").split())
    if not REPO.fullmatch(said) or ".." in said or "--" in said:
        raise Refusal(f"a model on Hugging Face is named org/name (Qwen/Qwen3-0.6B): letters, digits, '.', '_' and "
                      f"'-', not {said[:80]!r}")
    return said


class ModelSetting(Setting):
    """The model a server serves: a repository downloaded here (org/name) or a folder's whole path."""

    def clean(self, value):
        text = super().clean(value)
        if text is None:
            return None
        if os.path.isabs(text) or text.startswith("/"):
            return text
        return repository(text)


class ServedSetting(Setting):
    """The name the server answers to: no slash and no space (a harness names its model so)."""

    def clean(self, value):
        text = super().clean(value)
        if text is not None and not SERVED.fullmatch(text):
            raise Refusal(f"{self.label} is letters, digits, '.', '_', ':' and '-', with no slash or space: not "
                          f"{text[:60]!r}")
        return text


class ParserSetting(Setting):
    """A tool call parser, by the name vLLM's tool calling page gives it."""

    def clean(self, value):
        text = super().clean(value)
        if text is not None and not PARSER.fullmatch(text):
            raise Refusal(f"{self.label} is a parser's name as vLLM's tool calling page writes it (hermes, "
                          f"llama3_json, qwen3_coder): not {text[:60]!r}")
        return text


SETTINGS = (
    ModelSetting("model", "Model", "text",
                 note="a repository downloaded here (org/name, see Models), or a folder's whole path on this system"),
    ServedSetting("served", "Name it answers to", "text",
                  note="empty: the repository's last part in lower case; never with a slash"),
    Setting("share", "GPU memory share (percent)", "number", default=SHARE, min=SHARE_RANGE[0], max=SHARE_RANGE[1],
            note="taken when it starts and kept until it stops, used or not; vLLM's own default is 92"),
    Setting("context", "Context length (tokens)", "number", min=CONTEXT_RANGE[0], max=CONTEXT_RANGE[1],
            note="empty: the model's own; a coding harness wants 32,768 or more, which takes GPU memory"),
    ParserSetting("tools", "Tool call parser", "text",
                  note="the parser of the model's family, as vLLM's tool calling page names it (hermes, llama3_json, "
                       "qwen3_coder); empty: no tool calls, and a coding harness cannot act"),
)


def served_name(model: str) -> str:
    """The name a server answers to when none is set: its repository's (or folder's) last part, in lower case."""
    last = str(model or "").rstrip("/").replace("\\", "/").rsplit("/", 1)[-1].lower()
    cleaned = re.sub(r"[^a-z0-9._:-]+", "-", last).strip("-.") or "model"
    return cleaned[:128]


def answers_to(instance) -> str:
    """The name a local instance's server answers to (what a harness sends as its model): its own, else its model's
    last part in lower case; "" when it has no model."""
    served = str(instance.settings.get("served") or "").strip()
    model = str(instance.settings.get("model") or "").strip()
    return served or (served_name(model) if model else "")


def share_of(instance) -> int:
    """A local instance's GPU memory share, in percent (the plugin's default when it sets none)."""
    share = instance.settings.get("share")
    return share if isinstance(share, int) and not isinstance(share, bool) else SHARE


def _folder_model(p, model: str) -> str:
    path = Path(model)
    if not path.is_absolute():
        raise Refusal(f"{model[:120]} is no whole path: a model of yours is named by its folder's whole path")
    if mounts.foreign(path):
        raise Refusal(f"{path} is on another system's drive: a model there is that system's, served from there")
    if not path.is_dir():
        raise Refusal(f"{path} is not a folder here: name a folder that holds the model's files")
    return str(path)


def model_to_serve(p, instance) -> str:
    """What `vllm serve` is given for a local instance: its repository, downloaded here (a start is offline), or its
    folder. Refusal in words when it cannot be served so."""
    model = str(instance.settings.get("model") or "").strip()
    if not model:
        raise Refusal(f"set {instance.name}'s model first (Change…): vLLM serves one model, named when it starts")
    if os.path.isabs(model) or model.startswith("/"):
        return _folder_model(p, model)
    from . import models

    entry = models.cached(p, model, fresh=True)  # (a start is a click: the folder as it is now)
    if entry is None:
        raise Refusal(f"download {model} first (Models): a server here is started offline, so a start never "
                      "downloads")
    if entry.incomplete or not entry.snapshot:
        raise Refusal(f"{model}'s download is not whole ({entry.why or 'a download was stopped'}): download it "
                      "again (Models)")
    return entry.repo


def environment(p, key: str = "") -> dict[str, str]:
    """A server's variables: offline, its statistics and the Hub's telemetry off, the Hub's cache without its shared
    store, its folders the plugin's own, its output unbuffered (its log shows its progress as it comes), its key."""
    env = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "VLLM_DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_SHARED_BLOBS": "1", "HF_HOME": str(p.home / "models"),
           "VLLM_CACHE_ROOT": str(p.home / "cache"), "VLLM_CONFIG_ROOT": str(p.home / "config"),
           "PYTHONUNBUFFERED": "1"}
    if key:
        env[KEY_VARIABLE] = key
    return env


def launch(p, instance, key: str = "") -> children.Launch:
    """A local instance's server as it is started (the module's words). Refusal in words: vLLM not installed, no
    model, a repository not downloaded here or not whole, a folder that is not there or lies on another system's
    drive, a share outside 10 to 98."""
    head = release.program(p)
    if not head:
        raise Refusal("vLLM is not installed here: Install… first")
    target = model_to_serve(p, instance)
    settings = instance.settings
    served = str(settings.get("served") or "").strip() or served_name(target)
    if not SERVED.fullmatch(served):
        raise Refusal(f"{instance.name}'s name to answer to ({served[:60]!r}) holds a slash or a space: change it")
    share = share_of(instance)
    if not SHARE_RANGE[0] <= share <= SHARE_RANGE[1]:
        raise Refusal(f"{instance.name}'s GPU memory share is {share}%: {SHARE_RANGE[0]} to {SHARE_RANGE[1]}")
    host = EVERY if instance.shared else LOOPBACK
    argv = [*head, "serve", target, "--host", host, "--port", str(p.port_of(instance)), "--served-model-name", served,
            "--gpu-memory-utilization", f"{share / 100:.2f}"]
    context = settings.get("context")
    if isinstance(context, int) and not isinstance(context, bool):
        argv += ["--max-model-len", str(context)]
    tools = str(settings.get("tools") or "").strip()
    if tools:
        if not PARSER.fullmatch(tools):
            raise Refusal(f"{instance.name}'s tool call parser ({tools[:40]!r}) is no parser's name: change it")
        argv += ["--enable-auto-tool-choice", "--tool-call-parser", tools]
    argv.append("--disable-fastapi-docs")
    return children.Launch(tuple(argv), env=environment(p, key), cwd=str(p.home), drop=DROP,
                           secret=(KEY_VARIABLE,) if key else ())


def mark_untracked(p) -> bool:
    """vLLM's second switch for its statistics: an empty do_not_track file in its configuration folder (the plugin's
    own, VLLM_CONFIG_ROOT), made when it is not there. Whether it is there now."""
    marker = p.home / "config" / "do_not_track"
    try:
        if not marker.is_file():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_bytes(b"")
        return True
    except OSError:
        return False


def start_words(p, instance) -> str:
    """What a start of `instance` does, after the base's words."""
    model = str(instance.settings.get("model") or "").strip() or "its model (none is set yet: Change… first)"
    return (f"It loads {model} at once and takes {share_of(instance)}% of the GPU's memory until it is stopped, used "
            "or not; a first start compiles for minutes before it answers. It is started offline: nothing is asked "
            "of Hugging Face, and no usage statistics go to vLLM's makers.")


def share_words(p, instance) -> str:
    """What sharing a vLLM beyond this machine means, after the base's words (vLLM 0.33.0's security page names the
    paths its key leaves open, and what anyone who reaches them can do)."""
    return ("vLLM's key guards only the paths under /v1, /v2, /inference and /cohere. Its other paths answer without "
            "it, among them /invocations (the same inference), /tokenize, /metrics, /pause and /abort_requests (which "
            "halt or end what others asked) and /update_weights (which changes the model's weights), and its makers "
            "say the key alone does not secure it. Share it only on a network you trust.")


def _models(p, instance, rows) -> list[dict]:
    out = []
    local = instance.where == "local"
    share = share_of(instance)
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, Mapping) or row.get("parent"):
            continue  # a LoRA adapter's entry names its base as its parent
        root = str(row.get("root") or "")
        size = None
        if local:
            from . import models

            entry = models.cached(p, root) if root and not root.startswith("/") else None
            size = entry.size if entry is not None else None
        detail = root + (f" · {share}% of the GPU held while it runs" if local else "")
        out.append({"id": row.get("id"), "size": size, "context": row.get("max_model_len"), "loaded": True,
                    "tools": bool(instance.settings.get("tools")) if local else None, "detail": detail})
    return out


def look(p, at, instance) -> Seen:
    """What an instance answers now: GET /version (no JSON version: not vLLM), GET /v1/models (its one model, the
    entries without a parent; 401: it wants its key), GET /health (503: its engine has died). A local one that runs
    and does not answer yet is said so. Asked by the Models tab and a click, never by a status."""
    address = p.address(instance)
    try:
        said = at.get("/version")
    except EndpointError as e:
        if e.status == 0 and instance.where == "local" and instance.name in p.running():
            return Seen(False, NOT_YET)
        raise
    version = said.get("version") if isinstance(said, Mapping) else None
    if not isinstance(version, str) or not version.strip():
        return Seen(False, f"what answers at {address} is not vLLM: its /version names no version")
    version = version.strip()[:40]
    statistics = "off" if instance.where == "local" else "not known: its own setting where it was started"
    facts = {"version": version, "statistics": statistics}
    try:
        listed = at.get("/v1/models")
    except EndpointError as e:
        if e.refused:
            return Seen(False, f"vLLM {version} answers at {address}, and it wants its key (Key…)", version=version,
                        facts=facts)
        raise
    found = _models(p, instance, listed.get("data") if isinstance(listed, Mapping) else None)
    health = at.answer("GET", "/health", ok=(200, 503))
    if health.status == 503:
        then = "Stop, then Start" if instance.where == "local" else "it is started again where it runs"
        return Seen(False, f"vLLM {version} answers at {address}, but {DIED}: {then}", version=version,
                    models=tuple(found), facts={**facts, "engine": "died"})
    names = ", ".join(str(m["id"]) for m in found if m.get("id")) or "no model"
    return Seen(True, f"vLLM {version} answers at {address}: it serves {names}", version=version, models=tuple(found),
                facts=facts)


# -- what leaves this machine ------------------------------------------------------------------------------------------
def leaves(p) -> dict:
    """The table "What leaves this machine": every way vLLM, hf and the install reach outside, and what is switched
    off here. Words alone: nothing read, nothing run."""
    rows = [
        ["Usage statistics", ("off for a server started here (VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, "
                              "VLLM_DO_NOT_TRACK=1 and a do_not_track file in its configuration folder)"),
         "vLLM reports this machine's hardware and its settings to its makers (stats.vllm.ai) at its start and every "
         "10 minutes unless told not to; a found or remote vLLM's statistics are its own setting there"],
        ["Hugging Face", "asked by Look up and Download only",
         "a server is started offline: no check for newer files, no telemetry. The Hub's API is asked for a model's "
         "size, files and licence when you look it up; a download's files come from huggingface.co and the storage it "
         f"sends each one on to, which it names per request ({' and '.join(release.HUB_STORAGE)} when this plugin "
         "was built); your token, where you keep one, goes with a lookup and a download alone"],
        ["hf's own asks", "update check off (HF_HUB_DISABLE_UPDATE_CHECK=1), telemetry off",
         "hf asks huggingface.co once a day at most for its list of agent harnesses, to choose how it prints: nothing "
         "switches that off but its offline mode, in which it cannot download"],
        ["NVIDIA's kernels", "installed with vLLM (vllm download-kernels)",
         "a vLLM without FlashInfer's kernels (a found install, perhaps) asks edge.urm.nvidia.com at its start, "
         "whatever offline says; one installed here has them, and compiles none at its start"],
        (["Install", "on your click", "uv, vLLM and what it needs come from GitHub, Astral's mirror, PyPI, PyTorch's "
                                      "index and FlashInfer's index; nothing is looked for by itself afterwards"]
         if p.system == "linux" else
         ["Install", "nothing installs here", "vLLM is installed by the platform inside a WSL distribution, or on "
                                              "another Linux, on its own page"]),
        ["Its API pages", "off (--disable-fastapi-docs)",
         "its /docs page would load scripts from the internet in a browser"],
    ]
    return {"title": "What leaves this machine", "columns": [{"title": "What"}, {"title": "Here"},
                                                            {"title": "What it means"}], "rows": rows}


def size_said(size) -> str:
    return size_words(size) if isinstance(size, int) and size > 0 else "not said"


# the calls this module makes, by card (apis.py's names)
CALLS = {
    "vLLM's server API": ("GET /version", "GET /v1/models", "GET /health", "POST /v1/chat/completions"),
    "vllm, the command": ("vllm serve",),
    "Start at sign-in": ("systemctl --user daemon-reload", "systemctl --user enable", "systemctl --user start",
                         "systemctl --user stop", "systemctl --user disable --now", "systemctl --user reset-failed",
                         "systemctl --user show"),
}
