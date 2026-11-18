"""vLLM's models: looked up, downloaded, listed and deleted here (plugin-platform-vllm 0.1.0).

vLLM has no download, delete, load or unload over its API: one server serves one model, read from Hugging Face's
cache when it starts. So this plugin keeps a models folder of its own, home/models (HF_HOME; the cache is its hub/, in
Hugging Face's layout), and:

- **Looks a model up** at the Hub's API before anything is downloaded (`find`): its files, its exact size
  (GET /api/models/{repo}/treesize/main, the Hub's documented size of a folder) and its licence and gating (GET
  /api/models/{repo}, the model's card data). It needs nothing installed. Each lookup is kept an hour, 12 at most,
  newest first, for the table and for the download's second confirmation, which is built from it without asking again.
- **Downloads** it as a job (`pull`) with vLLM's own `hf download <repo> --quiet` into the models folder, hf told its
  folder, its telemetry and its update check off and the Hub's shared store of files off (each model's files stay in
  its own folder, so a delete frees them), the user's Hugging Face token given only where one is kept (as HF_TOKEN,
  never on a command line), its progress said from the folder's bytes every 2 s, Cancel ending hf (what came stays
  in the folder, as hf leaves it), and so does turning the plugin off. The folder is made before hf is started in it.
- **Lists** what is downloaded (`cached`), read from the folder itself every 60 s at most: each repository's files,
  counted once each through their links, and whether a download of it was stopped (its .incomplete files).
- **Deletes** one (`delete_model`), refused while a running server of this plugin serves it.

Each system keeps its own models on its own disk: with the folder on another system's drive (mounts.foreign), a
download and a delete are refused in words, as Install and Start are. A server is then started with one of them (its
instance's Model setting, or "Serve it…" from the table, which opens Change… with the instance's own port and
settings and the model filled in), offline."""
from __future__ import annotations

import os
import stat
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from liminal_libs import mounts
from liminal_libs.machines import children, download
from liminal_libs.machines.ai import ACCEPT_LICENCE, Refusal, exactly
from liminal_libs.machines.endpoint import EndpointError, Endpoint, Progress
from liminal_libs.machines.plugin import CommandError
from liminal_libs.machines.terminal import Cancelled
from liminal_libs.machines.world import size_words

from . import release, server

WHERE = "huggingface.co"
FOUND_S = 3600.0  # a lookup is kept an hour
FOUND_MOST = 12  # lookups kept at once, the newest first
FIND_S = 15.0  # an ask of the Hub's API waits at most this long
EXPAND = ("cardData", "gated", "siblings")  # what of a model's information is asked (its card, its gate, its files)
CACHE_S = 60.0  # the models folder is read again at most this often
REPOS_MOST = 64  # repositories listed at most
LOOKS_MOST = 20_000  # entries looked at in one repository's folder at most
PULL_S = 21600.0  # a download stops by itself after 6 hours
EVERY_S = 2.0  # how often a download's progress is said
ROOM = 1 << 30  # what a download leaves free besides its own size
PLACEHOLDER = "Qwen/Qwen3-0.6B, or any org/name of Hugging Face's"
# taken out of the platform's environment for hf (every pair of Liminal's besides)
HF_DROP = ("HF_*", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_*", "VLLM_*", "TRANSFORMERS_*", "PYTHON*", "VIRTUAL_ENV",
           "CONDA_*")
TOKEN_VARIABLE = "HF_TOKEN"
# a local instance's settings that are its model's own: Serve it… leaves them empty, so they follow a new model (the
# name it answers to, its repository's last part; its context, the model's own length)
FOLLOW = ("served", "context")


def _away(p) -> str:
    """"" or why this system does not fill or empty the models folder: the plugin's folder (home_problem), or its
    models folder through a link, on another system's drive (mounts.foreign), whose models are that system's to keep.
    A mount table read, nothing run."""
    trouble = p.home_problem()
    if trouble:
        return trouble
    try:
        mounts.owner_only(hub(p), "vLLM's models are downloaded and deleted by the system whose disk holds them")
    except mounts.NotHere as e:
        return " ".join(str(e).split())
    except Exception:  # noqa: BLE001 - a path that cannot be judged is this system's (home_problem's rule)
        return ""
    return ""


def downloading(p) -> str:
    """"" or, while a model is being downloaded, that in words: what Install… and Uninstall… wait for, since vLLM's
    own hf runs from the environment they would change."""
    with p._rt.lock:
        busy = p._rt.pulling
    return f"{busy} is being downloaded by vLLM's hf: Cancel it in its panel first, or let it end" if busy else ""


@dataclass(frozen=True)
class Found:
    """A model looked up: its repository as the Hub names it, where it was read, its page, when, its size in bytes
    (None: not said), its files, its licence in words, whether it is gated, why what is missing is missing, and what
    fits this machine's GPU as it was read then (the download's second confirmation says it without reading again)."""

    model: str
    where: str
    page: str
    at: float
    size: int | None = None
    files: int = 0
    licence: str = ""
    gated: bool = False
    why: str = ""
    fit: str = ""


@dataclass(frozen=True)
class Entry:
    """A repository downloaded here: its name (org/name, as its folder spells it), its folder, the bytes its files
    hold (each counted once, through its links), how many, the snapshot in use, whether a download of it was stopped
    (.incomplete files), whether all of it was looked at, and what could not be read of it."""

    repo: str
    path: Path
    size: int = 0
    files: int = 0
    snapshot: str = ""
    incomplete: bool = False
    whole: bool = True
    why: str = ""


def hub(p) -> Path:
    """The plugin's Hugging Face cache: home/models/hub."""
    return p.home / "models" / "hub"


def page_of(repo: str) -> str:
    return f"{release.HUB}/{repo}"


# -- the models folder ------------------------------------------------------------------------------------------------
def _repo_of(folder: Path) -> str:
    """A cache folder's repository: models--org--name as org/name (a name without an org as it is)."""
    rest = folder.name[len("models--"):]
    return rest.replace("--", "/", 1)


def _scan(folder: Path) -> tuple[int, int, bool, bool]:
    """What a repository's folder holds: (bytes, files, a download stopped, all of it looked at). Each file is
    counted once whatever links show it (a snapshot's links to its blobs, a blob's link into a shared store), by
    what it is; a link that leads nowhere counts nothing, nor do its refs and its .no_exist marks (names, no
    content)."""
    total = files = looked = 0
    stopped = False
    seen: set[tuple[int, int]] = set()
    for root, dirs, names in os.walk(folder):
        if Path(root) == folder:
            dirs[:] = [d for d in dirs if d not in ("refs", ".no_exist")]
        for name in names:
            looked += 1
            if looked > LOOKS_MOST:
                return total, files, stopped, False
            if name.endswith(".incomplete"):
                stopped = True
            try:
                st = os.stat(os.path.join(root, name))
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            total += st.st_size
            files += 1
    return total, files, stopped, True


def _snapshot(folder: Path) -> str:
    """The snapshot a repository's main ref names, else its newest; "" when it has none."""
    try:
        named = (folder / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        named = ""
    snapshots = folder / "snapshots"
    if named and (snapshots / named).is_dir():
        return named
    try:
        found = [s for s in snapshots.iterdir() if s.is_dir()]
    except OSError:
        return ""
    return max(found, key=lambda s: s.stat().st_mtime).name if found else ""


def read_cache(p) -> list[Entry]:
    """The repositories downloaded here, read from the folder now (no process, nothing asked): REPOS_MOST at most,
    by name."""
    try:
        folders = sorted((f for f in hub(p).iterdir() if f.name.startswith("models--") and f.is_dir()
                          and not f.is_symlink()), key=lambda f: f.name.lower())
    except OSError:
        return []
    out = []
    for folder in folders[:REPOS_MOST]:
        try:
            size, files, stopped, whole = _scan(folder)
            out.append(Entry(_repo_of(folder), folder, size, files, _snapshot(folder), stopped, whole))
        except OSError as e:
            out.append(Entry(_repo_of(folder), folder, why=f"it could not be read: {e}"))
    return out


def entries(p, fresh: bool = False) -> list[Entry]:
    """The models folder as last read, read again once CACHE_S old (`fresh`: now)."""
    now = p.out.clock()
    with p._rt.lock:
        kept = p._rt.cache
    if kept is not None and not fresh and 0 <= now - kept[0] < CACHE_S:
        return list(kept[1])
    found = read_cache(p)
    with p._rt.lock:
        p._rt.cache = (now, found)
    return list(found)


def forget_cache(p) -> None:
    with p._rt.lock:
        p._rt.cache = None


def cached(p, repo: str, fresh: bool = False) -> Entry | None:
    """The repository downloaded here by that name (its case as typed or as its folder spells it); None for none."""
    wanted = str(repo or "").strip().lower()
    return next((e for e in entries(p, fresh) if e.repo.lower() == wanted), None)


# -- the GPU ---------------------------------------------------------------------------------------------------------
def fit_words(size, gpus, share: int, name: str = "a server") -> str:
    """Whether a model's weights fit a vLLM server's share of the card, in words: the share is taken when it starts
    and kept until it stops, used or not; the weights must fit inside it, and what is left is its context cache."""
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        return "its size is not said"
    if gpus is None or not gpus.cards:
        why = getattr(gpus, "why", "") or "nvidia-smi says nothing"
        return f"no NVIDIA GPU is read here ({why}): what fits is not known"
    card = max(gpus.cards, key=lambda g: (g.total, g.free))
    budget = card.total * share // 100
    head = (f"{name} takes {share}% of the {card.name}'s memory ({size_words(budget)}) when it starts and keeps it "
            "until it stops, used or not; ")
    if size > budget:
        return head + (f"the weights ({size_words(size)}) are larger than that share: vLLM would not start with it "
                       "(a higher share, a smaller or a quantized model)")
    words = head + f"the weights ({size_words(size)}) fit inside it, and what is left is its context cache"
    if budget > card.free:
        words += (f"; only {size_words(card.free)} of it is free now, and vLLM starts only while its whole share is "
                  "free")
    return words


def _share_shown(p, shown) -> tuple[int, str]:
    if shown is not None and shown.where == "local":
        return server.share_of(shown), shown.name
    return server.SHARE, "a server"


# -- looking a model up ----------------------------------------------------------------------------------------------
def _keep(p, found: Found) -> None:
    with p._rt.lock:
        kept = [f for f in p._rt.found if f.model.lower() != found.model.lower()]
        p._rt.found = [found, *kept][:FOUND_MOST]
        p._rt.last = found.model


def lookups(p) -> list[Found]:
    """The lookups kept, the newest first: an hour at most."""
    now = p.out.clock()
    with p._rt.lock:
        p._rt.found = [f for f in p._rt.found if 0 <= now - f.at < FOUND_S]
        return list(p._rt.found)


def lookup(p, repo: str) -> Found | None:
    wanted = str(repo or "").strip().lower()
    return next((f for f in lookups(p) if f.model.lower() == wanted), None)


def _why(e: EndpointError, token: str) -> str:
    if e.status in (401, 403):
        return ("it is private or gated: huggingface.co shows it only to an account given access, with its token"
                + (", and the token kept here is refused" if token else " (none is kept here: Settings)"))
    if e.status == 404:
        return "huggingface.co knows no model by that name"
    if e.status == 429:
        return "huggingface.co asks for fewer requests now (429): try again in a few minutes"
    return " ".join(str(e).split())[:300]


def licence_of(info: Mapping, repo: str) -> tuple[str, str]:
    """A model's licence in words and the page its words are on, from its card's data (`license`, or `other` with
    `license_name` and `license_link`), else its licence tag; ("", its page) when it names none."""
    card = info.get("cardData") if isinstance(info.get("cardData"), Mapping) else {}
    named = card.get("license")
    if isinstance(named, list):
        named = ", ".join(str(n) for n in named if isinstance(n, str))
    named = str(named or "").strip()
    other = str(card.get("license_name") or "").strip()
    link = str(card.get("license_link") or "").strip()
    if not named:
        tags = info.get("tags") if isinstance(info.get("tags"), list) else []
        named = next((t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), "")
    words = (other or "other, named in its card") if named == "other" else named
    if link.startswith("https://"):
        where = link
    elif link and not link.startswith(("http:", "/")) and ".." not in link:
        where = f"{page_of(repo)}/blob/main/{link}"
    else:
        where = page_of(repo)
    return words[:200], where


def _gated(value) -> bool:
    return value is True or str(value or "").strip().lower() in ("auto", "manual", "true")


def find(p, model) -> dict:
    """A model looked up at the Hub's API: its files, its exact size and its licence, kept for its download. A read:
    nothing is downloaded or kept beyond this plugin's run state."""
    repo = server.repository(model)
    token = p.hf_token()
    at = Endpoint(release.HUB, key=token, timeout=FIND_S, transport=p.out.transport)
    now = p.out.clock()
    try:
        info = at.get(f"/api/models/{repo}", params={"expand": list(EXPAND)})
        if not isinstance(info, Mapping):
            raise EndpointError(f"GET /api/models/{repo}: its answer is not a model's information")
    except EndpointError as e:
        why = _why(e, token)
        _keep(p, Found(repo, WHERE, page_of(repo), now, why=why))
        p.note_hub(at)
        return p.said(f"{repo}: {WHERE} did not say its size or licence ({why})", False,
                      [f"asked at {WHERE}: a download of it would be made unseen"])
    named = info.get("id") if isinstance(info.get("id"), str) else repo
    canonical = named if server.REPO.fullmatch(named or "") else repo
    size, missing = None, ""
    try:
        tree = at.get(f"/api/models/{canonical}/treesize/main")
        said = tree.get("size") if isinstance(tree, Mapping) else None
        size = said if isinstance(said, int) and not isinstance(said, bool) and said > 0 else None
        missing = "" if size else "its size was not in the Hub's answer"
    except EndpointError as e:
        missing = f"its size was not said: {_why(e, token)}"
    p.note_hub(at)
    siblings = info.get("siblings") if isinstance(info.get("siblings"), list) else []
    files = sum(1 for s in siblings if isinstance(s, Mapping) and s.get("rfilename"))
    licence, where = licence_of(info, canonical)
    gated = _gated(info.get("gated"))
    share, name = _share_shown(p, p.shown())
    fit = fit_words(size, p.gpus(), share, name)
    _keep(p, Found(canonical, WHERE, where, now, size, files, licence, gated, missing, fit))
    lines = [fit, f"read at {WHERE}"]
    if gated:
        lines.append("gated: its files need the Hugging Face token of an account given access"
                     + ("; the one kept here is sent with its download" if token else " (Settings): none is kept"))
    if missing:
        lines.append(missing)
    return p.said(f"{canonical}: {server.size_said(size)} to download in {files} files; licence: "
                  f"{licence or 'not said'}", True, lines)


def clear_found(p) -> dict:
    with p._rt.lock:
        p._rt.found, p._rt.last = [], ""
    return p.said("the lookups are forgotten")


# -- downloading -----------------------------------------------------------------------------------------------------
def hf_environment(p, token: str) -> dict[str, str]:
    """hf's whole environment: the platform's without the Hub's, vLLM's, Transformers' and Python's own variables and
    every pair of Liminal's; its folder the plugin's, its telemetry, its update check, its progress bars and the
    shared store off, the user's token only where one is kept (and else no token sent at all)."""
    env = {"HF_HOME": str(p.home / "models"), "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_UPDATE_CHECK": "1",
           "HF_HUB_DISABLE_SHARED_BLOBS": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "DO_NOT_TRACK": "1",
           "NO_COLOR": "1", "PYTHONUNBUFFERED": "1"}
    if token:
        env[TOKEN_VARIABLE] = token
    else:
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    launch = children.Launch((), env=env, drop=(*p.dropped(), *HF_DROP))
    return children.environment(launch, base=p.out.env, system=p.system)


def _repo_bytes(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return _scan(folder)[0]


def _folder_of(p, repo: str) -> Path:
    return hub(p) / ("models--" + repo.replace("/", "--"))


def _second_ask(p, found: Found, folder: Path, free: int) -> str:
    """The words of a download's second confirmation, from its kept lookup alone (nothing asked, nothing run: it is
    said within the platform's one second)."""
    if found.why and not found.size and not found.licence:
        return (f"{found.where} did not say {found.model}'s size or licence ({found.why}): it would be downloaded "
                "unseen.")
    licence = found.licence or "not said"
    gated = " It is gated: your token is sent with the download." if found.gated else ""
    fit = f" {found.fit[0].upper()}{found.fit[1:]}." if found.fit else ""
    return (f"{found.model}: {server.size_said(found.size)} in {found.files} files from {found.where}, into {folder} "
            f"({size_words(free)} free). Licence: {licence}; its words are at {found.page}.{fit}{gated}")


class _Panel:
    """The lines and the cancel of a download asked without a job's panel (a test, another plugin): a cancel of its
    own, which a detach sets."""

    def __init__(self, log):
        self._log, self._stop = log, threading.Event()

    def __call__(self, line: str) -> None:
        if callable(self._log):
            try:
                self._log(line)
            except Exception:  # noqa: BLE001 - the download goes on without its panel
                pass

    def cancel(self) -> None:
        self._stop.set()

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set() or bool(getattr(self._log, "cancelled", False))


def pull(p, model, accept_licence=False, log=None) -> dict:
    """A model downloaded into this plugin's models folder as a job: refused before its first line where the name is
    none, vLLM does not run here, the folder is on another system's drive, vLLM is not installed here, it was not
    looked up, it is gated and no token is kept, or the folder has not the room; then asked a second time with its
    size and licence from the lookup (accept_licence). Its panel is kept in a slot of its own (`pull_panel`), so
    turning the plugin off cancels it whatever else was asked meanwhile."""
    repo = server.repository(model)
    here = p.runs_here()
    if here:
        raise Refusal(here)
    away = _away(p)
    if away:
        raise Refusal(away)
    have = p.installed()
    if have is None:
        raise Refusal("install vLLM first (Install…): its own hf command downloads its models")
    hf = release.hf_of(have)
    if not hf.is_file():
        raise Refusal(f"there is no hf in the environment of {have.path}: Hugging Face's command comes with vLLM's "
                      "environment")
    found = lookup(p, repo)
    if found is None:
        raise Refusal(f"look {repo} up first (Find a model): its size and licence are read before a download")
    token = p.hf_token()
    if found.gated and not token:
        raise Refusal(f"{found.model} is gated: it needs the Hugging Face token of an account that was given access "
                      "(Settings)")
    folder = hub(p)
    free = p.here.free_at(folder)
    if found.size and free < found.size + ROOM:
        raise Refusal(f"{found.model} needs {size_words(found.size)}; {folder} has {size_words(free)} free")
    with p._rt.lock:
        busy = p._rt.pulling
    if busy:
        raise Refusal(f"{busy} is being downloaded: one download at a time")
    if not exactly(accept_licence):
        raise Refusal(_second_ask(p, found, folder, free), accept=ACCEPT_LICENCE)
    panel = log if callable(getattr(log, "cancel", None)) else _Panel(log)
    with p._rt.lock:
        if p._rt.pulling:
            raise Refusal(f"{p._rt.pulling} is being downloaded: one download at a time")
        # its own slot, never the base's (an install's, which every install or uninstall asked empties, refused or not):
        # turning the plugin off cancels it, as the page's Cancel does
        p._rt.pulling, p._rt.pull_panel = found.model, panel
    try:
        return _download(p, found, hf, token, panel)
    finally:
        with p._rt.lock:
            p._rt.pulling = ""
            if p._rt.pull_panel is panel:
                p._rt.pull_panel = None
        forget_cache(p)


def _download(p, found: Found, hf: Path, token: str, panel) -> dict:
    target, folder = _folder_of(p, found.model), hub(p)
    panel(f"{found.model} is downloaded from {WHERE} (and the storage it sends each file on to) by vLLM's hf command "
          f"into {folder}; nothing is started")
    try:  # (a vllm of the user's own makes nothing of this plugin's folder: hf is started in this one, made now)
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return p.said(f"{found.model} was not downloaded: {folder} could not be made ({' '.join(str(e).split())})",
                      False)
    progress, stop = Progress(panel), threading.Event()

    def watch() -> None:
        while not stop.wait(EVERY_S):
            try:
                progress.say(_repo_bytes(target), found.size, found.model)
            except OSError:
                pass

    watcher = threading.Thread(target=watch, daemon=True, name="vllm-pull-progress")
    watcher.start()
    try:
        code = p.run_whole([str(hf), "download", found.model, "--quiet"], panel, env=hf_environment(p, token),
                           timeout=PULL_S, cancel=p.cancel_of(panel), cwd=str(folder), secret=(token,))
    except Cancelled:
        return p.said(f"cancelled: what came of {found.model} stays in {target} (hf's .incomplete files), and "
                      "Delete… removes it", False)
    except (CommandError, OSError, ValueError) as e:
        return p.said(f"{found.model} was not downloaded: {' '.join(str(e).split())}", False)
    finally:
        stop.set()
        watcher.join(5.0)
    if code != 0:
        return p.said(f"{found.model} was not downloaded: hf ended with {code} (its last lines are in the panel above)",
                      False)
    entry = cached(p, found.model, fresh=True)
    if entry is None or entry.incomplete or not entry.snapshot:
        return p.said(f"hf ended, but {found.model} is not whole in {hub(p)}", False)
    progress.end(f"{found.model}: {size_words(entry.size)} in {entry.files} files")
    return p.said(f"{entry.repo} is here ({size_words(entry.size)})", True,
                  [f"in {entry.path}",
                   f"serve it: Serve it… on the Models tab, or an instance's Model ({entry.repo})"])


# -- deleting --------------------------------------------------------------------------------------------------------
def _serving(p, repo: str) -> tuple[list[str], list[str]]:
    """The local instances set to serve `repo`: (those running now, the rest)."""
    wanted = repo.lower()
    users = [i for i in p.kept_instances().instances.values()
             if i.where == "local" and str(i.settings.get("model") or "").strip().lower() == wanted]
    running = set(p.running())
    return [i.name for i in users if i.name in running], [i.name for i in users if i.name not in running]


def delete_model(p, model) -> dict:
    """A model's files deleted from this plugin's models folder (its repository's folder, links as links, and its
    lock files). Refused: the folder on another system's drive; not downloaded here; being downloaded; served by a
    running server of this plugin."""
    repo = server.repository(model)
    away = _away(p)
    if away:
        raise Refusal(away)
    entry = cached(p, repo, fresh=True)
    if entry is None:
        raise Refusal(f"{repo} is not downloaded here: there is nothing to delete")
    with p._rt.lock:
        busy = p._rt.pulling
    if busy and busy.lower() == entry.repo.lower():
        raise Refusal(f"{entry.repo} is being downloaded: Cancel it in the panel first")
    running, idle = _serving(p, entry.repo)
    if running:
        raise Refusal(f"stop {', '.join(running)} first: it serves {entry.repo}")
    lines: list[str] = []
    try:
        freed = download.remove_tree(entry.path, p.home / "models")
    except (OSError, ValueError, mounts.NotHere) as e:
        forget_cache(p)
        return p.said(f"{entry.repo} is not deleted whole: {' '.join(str(e).split())}", False)
    locks = hub(p) / ".locks" / entry.path.name
    if os.path.lexists(locks):
        try:
            download.remove_tree(locks, p.home / "models")
        except (OSError, ValueError, mounts.NotHere) as e:
            lines.append(f"its lock files could not be removed ({e})")
    if (hub(p) / "blobs").is_dir():
        lines.append(f"{hub(p) / 'blobs'} is a store of files shared between repositories (made by another program's "
                     "hf): what of it no repository uses is left, for `hf cache prune`")
    if idle:
        lines.append(f"{', '.join(idle)} {'is' if len(idle) == 1 else 'are'} set to serve it: download it again before "
                     f"{'it starts' if len(idle) == 1 else 'they start'}")
    forget_cache(p)
    return p.said(f"{entry.repo} is deleted from {hub(p)} ({size_words(freed)} freed)", True, lines)


# -- the Models tab's part ---------------------------------------------------------------------------------------------
def _find_table(p, shown, can: str) -> dict:
    gpus = p.gpus()
    share, name = _share_shown(p, shown)
    with p._rt.lock:
        last = p._rt.last
    rows = []
    token = p.hf_token()
    for f in lookups(p):
        why = can or (f"{f.model} is gated, and no Hugging Face token is kept (Settings)" if f.gated and not token
                      else "")
        cell = {"form": "model-pull", "title": "Download…", "values": {"model": f.model},
                "label": f"Download {f.model}"}
        if why:
            cell.update(disabled=True, note=why)
        sub = f.where + (" · gated" if f.gated else "") + (f" · {f.why}" if f.why else "")
        rows.append([{"text": f.model, "sub": sub}, server.size_said(f.size), f.licence or "not said",
                     fit_words(f.size, gpus, share, name) if f.size else "–", cell])
    token = "kept: it is sent with a lookup and a download" if token else "none kept (Settings)"
    return {"title": "Find a model",
            "search": {"form": "model-find", "field": "model", "value": last, "placeholder": PLACEHOLDER},
            "note": (f"Looked up at {WHERE}'s API: a model's files, its size and its licence, before anything is "
                     f"downloaded. Your Hugging Face token: {token}."),
            "columns": [{"title": "Model"}, {"title": "Download", "num": True}, {"title": "Licence"},
                        {"title": "Fits this GPU"}, {"title": ""}],
            "rows": rows,
            "empty": (f"Type a model's name above (org/name), then Look up: its size and licence are read at {WHERE} "
                      "before anything is downloaded."),
            "actions": [{"hook": "clear_found", "args": [], "title": "Clear", "note": "forgets these lookups"}]}


def _serve_cell(p, shown, e: Entry, running) -> tuple[dict, str]:
    """Serve it… of a repository downloaded here, and why it cannot be asked now ("" when it can). For a local
    instance shown: Change… of it, opened with its own values as the base's Change… opens it (its port, its share, its
    parser), its model this one and the settings that are its old model's own (FOLLOW) left empty, so they follow the
    new one. Otherwise Add an instance… that serves it."""
    if shown is None or shown.where != "local":
        return ({"form": "ai-add", "title": "Serve it…", "values": {"where": "local", "model": e.repo},
                 "label": f"Add an instance that serves {e.repo}"}, "")
    values = {**p._change_values(shown), "model": e.repo, **dict.fromkeys(FOLLOW)}
    cell = {"form": "ai-change", "title": "Serve it…", "values": values, "label": f"Serve {e.repo} on {shown.name}",
            "note": (f"Change… of {shown.name} with {e.repo} as its model, on its own port {p.port_of(shown)}: its "
                     "GPU share and its tool call parser stay; the name it answers to and its context are left empty, "
                     "to follow the new model")}
    if str(shown.settings.get("model") or "").strip().lower() == e.repo.lower():
        return cell, f"{shown.name} is set to serve it already (Change… on Main changes its settings)"
    if shown.name in running:
        return cell, f"stop {shown.name} first: its model is read when it starts"
    return cell, ""


def _cache_table(p, shown, can: str) -> dict:
    """Downloaded here; `can`: "" or why nothing of it can be asked now (the folder on another system's drive): every
    Serve it… and Delete… disabled with those words."""
    gpus = p.gpus()
    share, name = _share_shown(p, shown)
    listed = p.kept_instances().instances.values()
    running = set(p.running())
    rows = []
    for e in entries(p):
        users = [i.name + (" (running)" if i.name in running else "") for i in listed
                 if i.where == "local" and str(i.settings.get("model") or "").strip().lower() == e.repo.lower()]
        sub = ("incomplete: a download was stopped" if e.incomplete else e.why or
               (f"snapshot {e.snapshot[:12]}" if e.snapshot else "no snapshot"))
        serve, why = _serve_cell(p, shown, e, running)
        why = can or why
        if e.incomplete:
            why = why or "its download is not whole: download it again first"
        if why:
            serve.update(disabled=True, note=why)
        delete = {"form": "model-delete", "title": "Delete…", "values": {"model": e.repo},
                  "label": f"Delete {e.repo}"}
        busy = [u for u in users if u.endswith("(running)")]
        if can:
            delete.update(disabled=True, note=can)
        elif busy:
            delete.update(disabled=True, note=f"stop {', '.join(u.split(' ')[0] for u in busy)} first: it serves it")
        size = size_words(e.size) + ("" if e.whole else "+")
        rows.append([{"text": e.repo, "sub": sub}, size, fit_words(e.size, gpus, share, name),
                     ", ".join(users) or "–", serve, delete])
    return {"title": "Downloaded here",
            "note": (f"This plugin's own models folder, {hub(p)} (Hugging Face's layout), read from the folder itself, "
                     "every minute at most. A server here is started offline with one of them."),
            "columns": [{"title": "Repository"}, {"title": "Size", "num": True}, {"title": "Fits its share"},
                        {"title": "Served by"}, {"title": ""}, {"title": ""}],
            "rows": rows,
            "empty": "Nothing is downloaded here yet: look a model up above, then Download…."}


ELSEWHERE = ("A vLLM elsewhere is not started, stopped, set up or given a model from here. Whether it reports usage "
             "statistics is its own setting, and cannot be told from here.")


def _elsewhere_table(shown, seen) -> dict:
    served = ", ".join(str(m["id"]) for m in seen.models) if seen is not None and seen.ok and seen.models else ""
    return {"title": f"{shown.name} runs elsewhere", "note": ELSEWHERE,
            "columns": [{"title": "What"}, {"title": "Here"}],
            "rows": [["Started, stopped, set up", "where it runs: not from here"],
                     ["Its model", served or "the one it was started with, as it lists it above"],
                     ["Usage statistics", "its own setting where it was started: not told from here"]]}


def forms() -> list[dict]:
    """The Models tab's own forms: a lookup (a read), a download (a job, its licence accepted a second time) and a
    delete (a danger)."""
    return [
        {"id": "model-find", "hook": "find", "title": "Look a model up",
         "fields": [{"name": "model", "label": "Model", "type": "text", "required": True, "placeholder": PLACEHOLDER,
                     "note": "org/name, as Hugging Face names it"}],
         "confirm": False},
        {"id": "model-pull", "hook": "pull", "title": "Download a model", "job": True,
         "fields": [{"name": "model", "label": "Model", "type": "fixed"},
                    {"name": ACCEPT_LICENCE, "type": "accept", "title": "Download it under its licence?",
                     "yes": "Accept and download",
                     "words": "{model} is downloaded under the licence named above. Cancel in the panel stops it."}],
         "confirm": {"title": "Download {model}?", "yes": "Go on",
                     "words": ("{model} is downloaded from huggingface.co (and the storage the Hub sends each file on "
                               "to) by vLLM's own hf command into this plugin's models folder; nothing is started. Its "
                               "size and licence are said next, before anything is downloaded. Its progress shows in "
                               "the panel below; Cancel stops it, and it stops by itself after 6 hours.")}},
        {"id": "model-delete", "hook": "delete_model", "title": "Delete a model",
         "fields": [{"name": "model", "label": "Model", "type": "fixed"}],
         "confirm": {"title": "Delete {model}?", "yes": "Delete", "danger": True,
                     "words": ("Its files are deleted from this plugin's models folder: this cannot be undone, and "
                               "only a download brings them back. An instance set to serve it starts again only "
                               "once it is downloaded again.")}},
    ]


def page(p, shown, seen) -> dict:
    """What vLLM adds to the Models tab (more): where this system downloads, Find a model and Downloaded here; for an
    instance that runs elsewhere, what is not done from here. Files and kept readings, the GPU's kept reading."""
    tables: list[dict] = []
    if not p.runs_here():
        away = _away(p)
        have = p.installed()
        can = away or ("" if have is not None else "install vLLM first (Install…): its own hf command downloads")
        tables += [_find_table(p, shown, can), _cache_table(p, shown, away)]
    if shown is not None and shown.where != "local":
        tables.append(_elsewhere_table(shown, seen))
    return {"tables": tables, "forms": forms() if tables and not p.runs_here() else [], "actions": []}


# the calls this module makes, by card (apis.py's names)
CALLS = {
    "Hugging Face Hub API": ("GET /api/models/{repo}", "GET /api/models/{repo}/treesize/main"),
    "hf, Hugging Face's command": ("hf download",),
}
