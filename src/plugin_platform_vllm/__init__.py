"""vLLM for Liminal's platform: a model server plugin (liminal-libs 1.62.0's ModelServer), drawn under the platform's
AI heading in the Inference group, its icon vLLM's own mark (the two-coloured V).

The user's words (2026-11-16, in order): "claude i need 3 plugins for inference serving local models on the platform,
:: lama.cpp, ollama and vLLM, i also need 3 harness plugins for the platform :: OpenCode, Aider, and Continue"; "they
will be classified as AI plugins"; "all three plugins need to allow installation and configuration of their
respective code"; "also remote connection to instances if possible"; "the plugins manage the services, the app can be
started @ boot like a service, ports can be configured via the plugin, the plugin should report conflicts". And
(2026-11-17): "all plugins are middleware", "even for other plugins", "and then the app object code".

What it is, as middleware: a ModelServer, so it answers the standard interface every inference plugin answers (its
instances, their starts and stops, their ports and conflicts, their keys, their start at boot, their models, a prompt
to try, `serving` and `models_of` for the harnesses, asked through the platform), and adds four hooks of its own for
vLLM's models (`find`, `clear_found`, `pull`, `delete_model`). The software under it is vLLM's server and its command,
uv, Hugging Face's hf and Hub, nvidia-smi and systemd's user units (apis.py: its External API).

- **Where it runs.** vLLM runs on Linux alone (its makers support no Windows build): on Linux x86-64 with glibc, a WSL 2
  distribution included, this plugin installs it, starts a server per model and downloads its models. On Windows it
  holds instances by their address alone: one inside WSL answers at this PC's 127.0.0.1:8000 and is added as found; the
  platform running inside that distribution installs and starts it on its own page.
- **Install** (release.py): uv 0.13.8 from its pinned archive, an environment on uv's own CPython 3.12.16, the vLLM
  0.33.0 wheel fetched and checked against its pinned sha256, then given to uv with PyTorch's CUDA 13.0 build, then
  FlashInfer's kernels (`vllm download-kernels`, with this plugin's uv first on PATH), all inside home/app/0.33.0 and
  put in use by home/app/CURRENT once whole. Its size (an estimate: its makers publish no total), its hosts and its
  licence are said first; the licence is accepted in a second confirmation; Cancel stops it. Nothing asks for an
  administrator, and nothing runs sudo. A vllm of the user's own on PATH is used as it is, never replaced.
- **A server** (server.py): one model each, started offline as a windowless child this plugin owns (or by its systemd
  user unit, when it starts at boot), bound to 127.0.0.1 unless shared (asked twice, with its key), its usage
  statistics off, its caches in the plugin's folder, its key by environment alone.
- **Models** (models.py): looked up at the Hub's API (size, files, licence, gate) before anything is downloaded;
  downloaded as a cancellable job with vLLM's own hf; listed from the plugin's own models folder; deleted there. vLLM
  has no load or unload: Start and Stop are its load and unload.

From the command line (reads only): python -m plugin_platform_vllm status | serving | models NAME | launch NAME."""
from __future__ import annotations

from liminal_libs.machines import children
from liminal_libs.machines.ai import HIDDEN, Installed, Package, Refusal
from liminal_libs.machines.endpoint import Endpoint
from liminal_libs.machines.modelserver import Instance, ModelServer, Seen, ServerRun
from liminal_libs.sources.keys import KeyVar

from . import apis, models, release, server
from .apis import APIS
from .release import Here

__version__ = "0.1.3"
__all__ = ["MACHINE", "VllmPlugin", "Here", "__version__"]

ABOUT = ("vLLM on this Linux or another machine: its environment installed, a server per model started and stopped "
         "here, its usage statistics off.")
TOKEN = KeyVar("LIMINAL_AI_VLLM_HF_TOKEN", label="Hugging Face token",
               hint=("optional: for gated or private models; it goes to huggingface.co with a lookup and a download "
                     "you ask for, never to a server"))


class VllmRun(ServerRun):
    """The plugin's run state (the base's and more): the lookups kept, the last name looked up, the models folder as
    last read, the download under way and its panel, the Hub's last answer."""

    def __init__(self):
        super().__init__()
        self.found: list = []  # models.Found, the newest first
        self.last = ""  # the name last looked up (the search box shows it)
        self.cache: tuple | None = None  # (when, [models.Entry])
        self.pulling = ""  # the repository being downloaded
        # its panel (its job's Output, or a panel of models'), cancelled when the plugin is turned off or the platform
        # stops: a slot of its own, since the base's (`job`) is an install's, emptied by every install or uninstall
        self.pull_panel = None
        self.hub: dict = {}  # the Hub's last answer, as Endpoint.seen said it
        self.libc: tuple | None = None  # this Linux's C library as Python read it (release.runs_here), once


class VllmPlugin(ModelServer):
    """vLLM's plugin: its install on this Linux, its servers (one model each), its models, its instances elsewhere."""

    name = "vllm"
    title = "vLLM"
    about = ABOUT
    order = 512
    ICON = "vllm"
    api = "2.2"
    apis = APIS
    LIBS_FLOOR = "1.62.0"
    DEFAULT_PORT = 8000
    NATIVE = "vllm"
    KEYED = True
    READY_S = 900.0  # a first start loads and compiles its model for minutes before it listens
    MODEL_COLUMNS = ()
    SETTINGS = server.SETTINGS
    HOOKS = (*ModelServer.HOOKS, "find", "clear_found", "pull", "delete_model")
    JOB_HOOKS = (*ModelServer.JOB_HOOKS, "pull")
    CANCEL_HOOKS = (*ModelServer.CANCEL_HOOKS, "pull")
    START_HOOKS = (*ModelServer.START_HOOKS, "pull")  # a download runs vLLM's hf: no install or uninstall meanwhile
    # who may ask its own changes (0.1.1; liminal-libs 1.66.0's word, which liminal-platform 0.34.0 reads): a model
    # downloaded and a downloaded model's files deleted are asked only from its page, never by another plugin nor by
    # an ask that names no one. Its own two alone: the names add up along the class line, so the base's changes (an
    # install, a start, a stop, a key: liminal-libs 1.99.0 says them on ModelServer) are the library's to say. The
    # lookups forgotten (clear_found) are the page's as well (0.1.2; the user, 2026-11-26: "Yes, closed by default"):
    # it empties what the Models tab keeps, a choice of the person at the page. With it every hook says who may ask it
    # (liminal-libs 1.107.0's conformance.warnings is empty). The lookup at the Hub (find) is the page's too (0.1.3;
    # the user, 2026-11-26, of reads made with a key: "Page-only"): it asks huggingface.co about a name of the
    # asker's choosing with your Hugging Face token where one is kept, so it is no longer a read anyone may ask
    PAGE_ONLY_HOOKS = ("pull", "delete_model", "clear_found", "find")
    RUN_STATE = VllmRun
    keys = (TOKEN,)

    def __init__(self, outside=None, here: Here | None = None):
        super().__init__(outside)
        self.here = here if here is not None else Here()

    @property
    def KEEPS(self) -> tuple:  # noqa: N802 - a declared word of the contract, as READ_HOOKS
        """What it keeps through the login beside its keys: its instances, and each one's key as its own pair."""
        stem = self.variable("instances").rsplit("_", 1)[0]  # LIMINAL_AI_VLLM
        return ((self.variable("instances"), "its instances: each one's name, where it is, its port, its model and "
                                             "settings, whether it is shared and whether it starts at boot"),
                (f"{stem}_<INSTANCE>_KEY", "an instance's key (Key…), a secret pair of its own"))

    # -- what every AI plugin says ------------------------------------------------------------------------------------
    def package(self) -> Package | None:
        return release.package(self)

    def installed(self) -> Installed | None:
        return release.installed(self)

    def install_into(self, log, cancel) -> list[str]:
        return release.install_into(self, log, cancel)

    def remove_from(self) -> list[str]:
        return release.remove_from(self)

    def runs_here(self) -> str:
        return release.runs_here(self)

    def systemd_runs(self) -> bool:
        return bool(self.here.systemd())

    def install(self, accept_licence=False, log=None) -> dict:
        """vLLM installed (or updated to the pinned 0.33.0) into this plugin's folder, as a job: the base's, refused
        first while a model is being downloaded (vLLM's own hf runs from the environment an install replaces)."""
        busy = models.downloading(self)
        if busy:
            raise Refusal(busy)
        return super().install(accept_licence, log)

    def uninstall(self, accept_removal=False) -> dict:
        """vLLM removed from this plugin's folder, asked twice: the base's, refused first while a model is being
        downloaded (vLLM's own hf runs from the folder an uninstall removes)."""
        busy = models.downloading(self)
        if busy:
            raise Refusal(busy)
        return super().uninstall(accept_removal)

    def status(self) -> dict:
        """Its Main (the base's: the install, its instances, main_more), Install… and Uninstall… disabled while a
        model is being downloaded, the download said as why."""
        out = super().status()
        busy = models.downloading(self)
        if busy:
            for action in out.get("actions") or ():
                if (isinstance(action, dict) and action.get("form") in ("ai-install", "ai-uninstall")
                        and not action.get("disabled")):
                    action.update(disabled=True, note=busy)
        return out

    def app_stopping(self) -> None:
        """The platform stops, or the plugin is turned off (its detach asks this): a download under way asked to stop,
        as the page's Cancel asks it (what came stays in the models folder), then the servers a click started stopped
        (the base's). It bears a second call."""
        with self._rt.lock:
            panel = self._rt.pull_panel
        if panel is not None:
            try:
                panel.cancel()
            except Exception:  # noqa: BLE001 - a panel that takes no cancel: the download ends by itself
                pass
        super().app_stopping()

    # -- what a model server says -------------------------------------------------------------------------------------
    def launch(self, instance: Instance, key: str = "") -> children.Launch:
        return server.launch(self, instance, key)

    def prepared(self, instance: Instance, *, mark: bool = True) -> children.Launch:
        """The base's launch as it is started, and vLLM's second switch for its statistics made sure of (`mark`: the
        do_not_track file in its configuration folder; the command line's reads leave it be)."""
        launch = super().prepared(instance)
        if mark:
            self.mark_untracked()
        return launch

    def look(self, at: Endpoint, instance: Instance) -> Seen:
        return server.look(self, at, instance)

    def start_words(self, instance: Instance) -> str:
        return server.start_words(self, instance)

    def share_words(self, instance: Instance) -> str:
        return f"{super().share_words(instance)} {server.share_words(self, instance)}"

    def serving(self, name: str = "") -> dict:
        """What it offers the other AI plugins (the base's rows), each local instance's model said as the name its
        server answers to: what a harness sends as its model, never the repository it loads."""
        out = super().serving(name)
        kept = self.kept_instances().instances
        for row in out.get("instances", []):
            instance = kept.get(row.get("name"))
            if instance is not None and instance.where == "local":
                row["model"] = server.answers_to(instance)
        return out

    def more(self, shown: Instance | None, seen: Seen | None) -> dict:
        return models.page(self, shown, seen)

    def main_more(self) -> dict:
        out: dict = {"tables": [server.leaves(self), release.lacks(self)]}
        if self.system == "linux":
            out["pinned"] = (f"vLLM {release.VERSION} (CUDA 13.0 wheels, PyTorch {release.TORCH}), uv {release.UV}, "
                             f"{release.PYTHON_SAID}")
        return out

    def api_facts(self) -> dict:
        """What it learned while it ran, by card, asking nothing: what each instance answered, the Hub's last
        answer and the lookups kept, the install here (files looked at), the pins."""
        out: dict = {}
        seen = self.seen_facts()
        if seen:
            out[apis.SERVER] = seen
        with self._rt.lock:
            hub, kept = dict(self._rt.hub), len(self._rt.found)
        if hub.get("at"):
            status = hub.get("status") or "no answer"
            out[apis.HUB] = {"Last asked": f"status {status} in {hub.get('seconds', 0):g} s"
                                           + (f": {hub['error']}" if hub.get("error") else ""),
                             "Lookups kept": str(kept)}
        try:
            have = self.installed()
        except Exception:  # noqa: BLE001 - a fact that cannot be had is left out
            have = None
        if have is not None:
            out[apis.COMMAND] = {"Installed": f"{have.version or 'version not read'} at {have.path}"
                                              + (" (yours, used as it is)" if have.how == "found" else "")}
        if self.system == "linux":
            out[apis.UV] = {"Pinned": f"uv {release.UV}, {release.PYTHON_SAID}"}
        return out

    # -- the pieces its modules share ---------------------------------------------------------------------------------
    def gpus(self):
        """This machine's NVIDIA cards, the kept reading (nvidia-smi, windowless: a tab and a job, never a status)."""
        return self._gpus()

    def hf_token(self) -> str:
        """The user's Hugging Face token, kept through the login (Settings); "" when none is."""
        return self.pair(TOKEN.name)

    def said(self, words: str, ok: bool = True, lines=()) -> dict:
        """A hook's answer, every secret the plugin knows taken out of it."""
        return self._reply(words, ok, lines)

    def note_hub(self, at: Endpoint) -> None:
        with self._rt.lock:
            self._rt.hub = dict(at.seen)

    def mark_untracked(self) -> bool:
        return server.mark_untracked(self)

    def stream_whole(self, argv, line, *, env, cwd=None, timeout: float = 1800.0, cancel=None) -> int:
        """A command run to its end with `env` as its whole environment (uv's, hf's: made here with what they must
        not inherit taken out), windowless, each line to `line`: children.stream, or the Outside's streamer."""
        args = [str(a) for a in argv]
        if self.out.streamer is not None:
            return self.out.streamer(args, line, env=dict(env), cwd=cwd, timeout=timeout, cancel=cancel)
        return children.stream(args, line, env=dict(env), cwd=cwd, timeout=timeout, cancel=cancel,
                               popen=self.out.popen, system=self.system)

    def run_whole(self, argv, log, *, env, timeout: float, cancel=None, cwd=None, secret=()) -> int:
        """`stream_whole` with its lines to a job's panel, every secret named taken out of them first."""
        hidden = sorted({s for s in secret if isinstance(s, str) and len(s) >= 4}, key=len, reverse=True)

        def line(text: str) -> None:
            for value in hidden:
                text = text.replace(value, HIDDEN)
            if callable(log):
                try:
                    log(text)
                except Exception:  # noqa: BLE001 - the work goes on without its panel
                    pass

        stop = cancel if cancel is not None else self.cancel_of(log)
        return self.stream_whole(argv, line, env=env, cwd=cwd, timeout=timeout, cancel=stop)

    # -- its own hooks ------------------------------------------------------------------------------------------------
    def find(self, model) -> dict:
        """A model looked up at the Hub's API before anything is downloaded: its files, its size and its licence."""
        return models.find(self, model)

    def clear_found(self) -> dict:
        """The lookups kept on the Models tab forgotten."""
        return models.clear_found(self)

    def pull(self, model, accept_licence=False, log=None) -> dict:
        """A model downloaded into this plugin's models folder by vLLM's hf, as a job its user may cancel."""
        return models.pull(self, model, accept_licence, log)

    def delete_model(self, model) -> dict:
        """A downloaded model's files deleted from this plugin's models folder, unless a running server serves it."""
        return models.delete_model(self, model)


MACHINE = VllmPlugin()
