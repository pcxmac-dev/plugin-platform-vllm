"""What Install brings, what is installed here and what this system lacks (plugin-platform-vllm 0.1.0).

The pins come from what the makers publish about their releases, read on 2026-11-16 without downloading anything
(PyPI's JSON for vLLM 0.33.0's wheel, uv 0.13.8's release JSON and .sha256 files: the build's figures, vllm.md and
uv.md). Two files are fetched by this plugin itself, each checked against the size and the sha256 pinned here before
it is used: uv's archive (from GitHub, which sends the file on from its release-assets host) and the vLLM wheel (from
PyPI's file host). Everything else of the install uv and FlashInfer's installer take as their indexes give it, over
https: that is said before the install, never claimed checked.

The layout is the base's one (machines/ai.py): the install of 0.33.0 is built in home/app/0.33.0, put in use by
home/app/CURRENT once it is whole, and every other folder of home/app/ is removed then:

    home/app/0.33.0/uv/bin/uv         uv itself, unpacked from its archive
    home/app/0.33.0/uv/python/        the CPython 3.12.16 uv downloads for the environment (it stays with it)
    home/app/0.33.0/venv/             the environment: bin/vllm, bin/hf, its packages
    home/downloads/                   the two archives and uv's cache while an install runs (removed after a good one)

What a found install means: a `vllm` on this Linux's PATH that is not this plugin's (its user's own environment) is
used as it is to serve local instances, its version read from its environment's files alone, and is never updated,
replaced or removed from here. On Windows nothing installs: vLLM's makers support no Windows build."""
from __future__ import annotations

import math
import os
import platform
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from liminal_libs.machines import autostart, download, linux, uv
from liminal_libs.machines.ai import Installed, Package, Refusal, version_tuple
from liminal_libs.machines.plugin import CommandError
from liminal_libs.machines.world import size_words

# -- the pins (figures/vllm.md table 1, figures/uv.md's first table) --------------------------------------------------
VERSION = "0.33.0"  # PyPI's 0.33.0 of 2026-11-02 (GitHub's release of it sits on the tag v0.33.0rc3)
PIN = VERSION  # the folder the install is built in: home/app/0.33.0
TORCH = "cu130"  # PyTorch's build for CUDA 13.0: the release's wheels are CUDA 13.0 only ("auto" may choose cu132)
DRIVER = 580  # CUDA 13 needs NVIDIA's driver R580 or newer
PYTHON = "3.12"  # inside the wheel's <3.15,>=3.11; at uv 0.13.8 it is CPython 3.12.16, build 20261110
PYTHON_SAID = "CPython 3.12.16"
UV = "0.13.8"
UV_FILE = "uv-x86_64-unknown-linux-gnu.tar.gz"  # Linux x86-64, glibc 2.17 or newer: one folder holding uv and uvx
UV_SIZE = 16_855_069
UV_SHA256 = "5acfd9177cfecf0bf87578f059728215ccc884388988f55f7a65041b57387d91"
UV_RELEASE = f"https://github.com/astral-sh/uv/releases/download/{UV}/"
WHEEL = "vllm-0.33.0-cp38-abi3-manylinux_2_28_x86_64.whl"  # the CUDA 13.0 build, the only one vllm==0.33.0 takes here
WHEEL_SIZE = 336_361_138
WHEEL_SHA256 = "4b6bdec4ab269990bf70d45a3c1e94c3760a27064513760193b26d6f0da883aa"
WHEEL_URL = ("https://files.pythonhosted.org/packages/8b/a8/"
             f"92e278093df40fde4c4bfd6572704bb8f398d6a2280d8c82cb5efaf12047/{WHEEL}")
ASSET_HOSTS = ("release-assets.githubusercontent.com",)  # where a GitHub release file is sent on to (a 302)
HUB = "https://huggingface.co"  # the Hugging Face Hub: its API for a lookup (models.py), its pages for people
# where the Hub sent a model's large files on to when the figures read one: it names them per request, in an answer's
# Location and Link (figures/vllm.md Hosts, Not read 7). hf reaches them on a download; the plugin asks none of them
HUB_STORAGE = ("us.aws.cdn.hf.co", "cas-server.xethub.hf.co")
# every host the install reaches, said before it: uv's archive (GitHub and its asset host), uv's Python (Astral's
# mirror first, GitHub after a failure), the wheel and the packages (PyPI), PyTorch's cu130 index and its files, and
# FlashInfer's kernels (its index, whose rows link to GitHub's release files)
HOSTS = ("github.com", "release-assets.githubusercontent.com", "releases.astral.sh", "pypi.org",
         "files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org", "flashinfer.ai")

# -- sizes, room and time (figures/vllm.md table 6, Notes 1 to 3) ------------------------------------------------------
PYTHON_BYTES = 34_709_145  # uv 0.13.8's CPython 3.12.16 for Linux x86-64, the archive uv fetches (figures/uv.md)
READ_BYTES = 6_497_397_737 + UV_SIZE + PYTHON_BYTES  # the 40 files read, uv's archive and its Python: a floor (6.1 GiB)
ABOUT = 7 << 30  # an estimate said as one: its makers publish no total, and 79 of its requirements were not read
ON_DISK = 10 << 30  # what the install takes on disk once whole: an estimate (no figure says it: vllm.md Not read 2)
PACKAGES_BYTES = 820_595_976 + 2_202_848_471 + 164_559_252  # what uv takes beside the wheel: PyTorch, NVIDIA, GPU pins
KERNELS_BYTES = 2_973_032_900  # what `vllm download-kernels` takes: FlashInfer's cubin and its six cu130 providers
RATE = 250_000  # bytes a second: 2 Mbit/s, the slowest line a step is given the time for
MARGIN = 1.5  # what is not read (the requirements' own) is given half again
# The most an install holds at once: uv keeps each package in its cache and copies it into the environment
# (UV_LINK_MODE=copy), and its cache goes only once the install is put in use, so then both lie side by side, each the
# on-disk estimate given half again, beside the two files fetched here and uv's Python (30.4 GiB)
PEAK = 2 * int(ON_DISK * MARGIN) + WHEEL_SIZE + UV_SIZE + PYTHON_BYTES
NEED_FREE = -(-PEAK // (1 << 30)) << 30  # the free room asked for before an install: the peak in whole GiB (31 GiB)


def seconds_for(size: int) -> float:
    """The time a step that downloads `size` bytes is given: at RATE, MARGIN over, in whole ten minutes, ten at
    least."""
    return float(max(600, math.ceil(size * MARGIN / RATE / 600) * 600))


VENV_S = seconds_for(PYTHON_BYTES)  # uv's Python, unpacked
WHEEL_S = seconds_for(WHEEL_SIZE)
PACKAGES_S = seconds_for(PACKAGES_BYTES)
KERNELS_S = seconds_for(KERNELS_BYTES)

# -- what every command of an install runs with ------------------------------------------------------------------------
# taken out of the platform's environment besides uv's own (uv.DROP) and Liminal's: nothing set elsewhere steers it
INSTALL_DROP = ("VLLM_*", "HF_*", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_*", "TRANSFORMERS_*", "FLASHINFER_*")
# laid over it: vLLM's usage statistics off (only "1" counts), the Hub's telemetry off
QUIET = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "VLLM_DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
LINUX_NULL = "/dev/null"  # (a Linux path: vLLM installs only there)

LICENCE = ("Apache-2.0, vLLM's own. What it brings carries its own terms, which nothing here asks you to accept: "
           "PyTorch (BSD-3-Clause, with the licences of what its wheel holds), NVIDIA's CUDA runtime (NVIDIA's own "
           "proprietary terms), FlashInfer's kernels (Apache-2.0), Hugging Face's libraries (Apache-2.0), uv (MIT or "
           "Apache-2.0) and its Python (the PSF's licence). Each model carries its own licence, said before it is "
           "downloaded.")
PARTS = (f"uv {UV} ({UV_FILE}, from GitHub) and a {PYTHON_SAID} of its own, then vLLM {VERSION} ({WHEEL}, 336 MB, "
         "from PyPI) with PyTorch 2.14.0 built for CUDA 13.0 (555 MB, from PyTorch's own index), NVIDIA's CUDA 13 "
         "runtime (2.2 GB, from PyPI) and the packages vLLM pins, then FlashInfer's GPU kernels, up to 3.0 GB from "
         "flashinfer.ai and GitHub by `vllm download-kernels` (its makers publish no total: the size said is an "
         f"estimate, and it takes some 10 GB on disk; {size_words(NEED_FREE)} free is asked for, since uv's cache lies "
         "beside the environment until the install is whole)")
CHECKED = ("uv's archive and the vLLM wheel are checked against the sha256 pinned in this plugin; what uv and "
           "FlashInfer's installer take from PyPI, PyTorch's index and FlashInfer's index comes over https as those "
           "indexes give it, and no sum pinned here checks it.")
WINDOWS = ("vLLM runs on Linux only: its makers support no Windows build. On Windows it is installed and started by "
           "the platform running inside a WSL distribution, on that platform's own page; a server there or on "
           "another machine is added here by its address.")
WSL1 = ("vLLM does not run under WSL 1, which has no Linux kernel and no GPU: make this distribution WSL 2 "
        "(`wsl --set-version <its name> 2`, from Windows)")
MUSL = ("vLLM's wheels are built for glibc (manylinux_2_28), and this Linux's C library is musl: it is not installed "
        "here")
FOUND_NOTE = (f"your own environment: it is used as it is, started with {VERSION}'s arguments, and is never updated, "
              "replaced or removed from here")
NO_GPU = ("vLLM needs an NVIDIA GPU: nvidia-smi reads none here ({why}). Instances elsewhere can still be added by "
          "their address")


@dataclass(frozen=True)
class Here:
    """What this machine is, read from Python and from files alone (nothing run, nothing asked): a test's stand-ins.
    `machine`: its processor (platform.machine); `release`: its kernel's release (platform.release); `libc`: its C
    library and version (platform.libc_ver); `exists`: whether a path is there; `free`: the bytes free on the disk
    holding a folder; `systemd`: whether systemd is its init."""

    machine: Callable[[], str] = platform.machine
    release: Callable[[], str] = platform.release
    libc: Callable[[], tuple] = platform.libc_ver
    exists: Callable[[str], bool] = os.path.exists
    free: Callable[[Path], int] | None = None
    systemd: Callable[[], bool] = linux.systemd_runs

    def free_at(self, folder) -> int:
        """The bytes free on the disk that holds `folder` (its nearest parent that is there, when it is not yet)."""
        if self.free is not None:
            return int(self.free(Path(folder)))
        place = Path(folder)
        while not place.exists() and place != place.parent:
            place = place.parent
        return int(shutil.disk_usage(place).free)


# -- what is there ---------------------------------------------------------------------------------------------------
def venv_in(folder: Path) -> Path:
    return Path(folder) / "venv"


def vllm_in(folder: Path) -> Path:
    """The vllm program of an install built in `folder` (a Linux environment's bin/)."""
    return venv_in(folder) / "bin" / "vllm"


def uv_in(folder: Path) -> Path:
    """uv itself in an install's folder."""
    return uv.program_in(Path(folder) / "uv" / "bin", windows=False)


def dist_version(program) -> str:
    """The version of vLLM an environment holds, from its files alone: the vllm-<version>.dist-info folder in the
    site-packages beside the environment's Python ("" when none is found). `program`: its bin/vllm (or the link to
    it)."""
    seen: set[str] = set()
    for path in (Path(program), Path(os.path.realpath(program))):
        root = path.parent.parent
        if str(root) in seen:
            continue
        seen.add(str(root))
        try:
            found = sorted(root.glob("lib/python3*/site-packages/vllm-*.dist-info"))
        except OSError:
            continue
        for info in found:
            said = re.fullmatch(r"vllm-(\d[0-9A-Za-z.+!-]*)\.dist-info", info.name)
            if said and info.is_dir():
                return said.group(1)
    return ""


def installed(p) -> Installed | None:
    """What is installed here, files looked at only: this plugin's install (the folder app/CURRENT names, its
    bin/vllm there); else, while none is in use, a vllm of the user's own on PATH (found); on Windows none."""
    if p.system != "linux":
        return None
    folder = p.current()
    if folder is not None:
        program = vllm_in(folder)
        return Installed(folder.name, str(program), "plugin") if program.is_file() else None
    found = p.out.which("vllm")
    if not found:
        return None
    return Installed(dist_version(found), str(found), "found", FOUND_NOTE)


def program(p, have: Installed | None = None) -> tuple[str, ...]:
    """The head of a server's command line: the vllm program installed (this plugin's, or the user's own); () when
    none is."""
    have = p.installed() if have is None else have
    return (have.path,) if have is not None else ()


def hf_of(have: Installed) -> Path:
    """Hugging Face's hf command of an install's environment (huggingface_hub comes with vLLM): beside its vllm; or,
    where that vllm is a link into an environment of its own (pipx's and `uv tool`'s ~/.local/bin/vllm, which leave hf
    in the tool's environment), beside the program it leads to. The first of the two when neither holds one."""
    beside = Path(have.path).parent / "hf"
    if beside.is_file():
        return beside
    try:
        real = Path(os.path.realpath(have.path)).parent / "hf"
    except (OSError, ValueError):
        return beside
    return real if real.is_file() else beside


# -- where it runs -----------------------------------------------------------------------------------------------------
def _libc(p) -> tuple[str, str]:
    """This Linux's C library and its version, as Python reads them from its own program (a file read, nothing run),
    read once while the plugin lives: ("", "") when it cannot tell."""
    with p._rt.lock:
        kept = p._rt.libc
    if kept is None:
        try:
            libc, said = p.here.libc()
            kept = (str(libc or ""), str(said or ""))
        except (OSError, ValueError, TypeError):
            kept = ("", "")
        with p._rt.lock:
            p._rt.libc = kept
    return kept


def runs_here(p) -> str:
    """"" where vLLM installs and starts here (Linux on x86-64 with glibc, a WSL 2 distribution included), else why
    not, in words. Nothing is run to tell: Python's own reading of the machine, and a file looked for."""
    if p.system != "linux":
        return WINDOWS
    machine = str(p.here.machine() or "").strip().lower()
    if machine not in ("x86_64", "amd64"):
        return (f"this plugin installs and starts vLLM for x86-64 only, and this machine is {machine or 'not said'}: "
                "an instance elsewhere can be added by its address")
    if p.wsl and linux.wsl_generation(str(p.here.release() or "")) == 1:
        return WSL1
    libc, said = _libc(p)
    if p.here.exists("/etc/alpine-release") or (libc and libc != "glibc"):
        return MUSL
    if libc == "glibc" and said and version_tuple(said) < (2, 28):
        return (f"vLLM's wheels need glibc 2.28 or newer (manylinux_2_28), and this Linux has glibc {said}: it is not "
                "installed here")
    return ""


def package(p) -> Package | None:
    """What Install brings: on Linux x86-64 (WSL 2 included) vLLM 0.33.0 and what it needs; elsewhere none."""
    if p.system != "linux" or str(p.here.machine() or "").strip().lower() not in ("x86_64", "amd64"):
        return None
    keeps = (f"Its compile caches ({p.home / 'cache'}) are deleted with it, so each model's next first start compiles "
             f"again, for minutes; its models ({p.home / 'models'}), its logs, its configuration folder and your "
             "instances stay.")
    return Package("vLLM", VERSION, ABOUT, LICENCE, HOSTS, parts=PARTS, keeps=keeps, pin=PIN, checked=CHECKED)


def uv_source() -> download.Source:
    return download.Source(UV_RELEASE + UV_FILE, UV_FILE, UV_SIZE, UV_SHA256, ASSET_HOSTS)


def wheel_source() -> download.Source:
    return download.Source(WHEEL_URL, WHEEL, WHEEL_SIZE, WHEEL_SHA256)


# -- the install -------------------------------------------------------------------------------------------------------
def environment(p, folder: Path) -> dict[str, str]:
    """The whole environment every command of an install is run with: the platform's without uv's own variables,
    pip's, Python's, vLLM's, the Hub's and every pair of Liminal's (uv.child_env), uv's own settings over it
    (everything it keeps under `folder`, its cache in home/downloads/uv), and vLLM's statistics and the Hub's telemetry
    off."""
    env = uv.child_env(folder, base=p.out.env, drop=(*p.dropped(), *INSTALL_DROP), system=p.system,
                       cache=p.home / "downloads" / "uv")
    env.update(QUIET)
    return env


def kernels_environment(p, env: dict[str, str], folder: Path) -> dict[str, str]:
    """The environment of `vllm download-kernels`: the install's, this plugin's own uv first on PATH (FlashInfer's
    installer then runs that uv, `uv pip install --python <the environment's python>`, under the install's uv
    settings: not a uv of the user's, and not the environment's pip), and pip held to nothing of the user's should it
    run all the same (no configuration file, its cache in home/downloads/pip, no version check, no question)."""
    out = dict(env)
    first = str(Path(folder) / "uv" / "bin")
    named = next((k for k in out if k.upper() == "PATH"), "PATH")
    out[named] = f"{first}:{out[named]}" if out.get(named) else first
    out.update({"PIP_CONFIG_FILE": LINUX_NULL, "PIP_CACHE_DIR": str(p.home / "downloads" / "pip"),
                "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1"})
    return out


def _driver(text: str) -> int:
    said = re.match(r"\s*(\d+)", str(text or ""))
    return int(said.group(1)) if said else 0


def _gpu_checked(p, say) -> None:
    """The install's first refusals that need nvidia-smi (a job may run it, a status never): no NVIDIA card read, or
    a driver older than DRIVER."""
    gpus = p.gpus()
    if not gpus.cards:
        raise Refusal(NO_GPU.format(why=gpus.why or "no answer"))
    card = max(gpus.cards, key=lambda g: (g.total, g.free))
    driver = _driver(card.driver)
    if driver < DRIVER:
        where = " (it is Windows' driver: update it there)" if p.wsl else ""
        raise Refusal(f"vLLM {VERSION}'s CUDA 13 wheels need NVIDIA's driver {DRIVER} or newer; this one is "
                      f"{card.driver or 'not said'}{where}")
    say(f"the GPU: {card.name}, {size_words(card.total)}, driver {card.driver}: CUDA 13's wheels need {DRIVER} or "
        "newer")


def _room(p) -> None:
    free = p.here.free_at(p.home)
    if free < NEED_FREE:
        raise Refusal(f"vLLM's install needs about {size_words(NEED_FREE)} free in {p.home}, and {size_words(free)} is "
                      "free there: at its peak uv's cache and the environment lie side by side (uv copies each package "
                      f"out of its cache, which goes once the install is in use), some {size_words(ON_DISK)} each by "
                      "an estimate, given half again, beside the files fetched for it")


def _run_step(p, argv, log, *, env, timeout, cancel, cwd, what: str) -> None:
    code = p.run_whole(argv, log, env=env, timeout=timeout, cancel=cancel, cwd=cwd)
    if code != 0:
        raise CommandError(f"{what} ended with {code}: its last lines are in the panel above")


def _forget(path: Path, inside: Path) -> list[str]:
    """A download no longer needed once the install is whole, removed (a file or uv's cache); its line."""
    if not os.path.lexists(path):
        return []
    try:
        freed = download.remove_tree(path, inside)
    except (OSError, ValueError) as e:
        return [f"{path} could not be removed ({e}): the next uninstall removes it"]
    return [f"removed {path.name} from downloads/ ({size_words(freed)})"]


def install_into(p, log, cancel) -> list[str]:
    """vLLM installed into its own folder, as a job: the GPU and the room looked at first (refused in words), uv's
    archive fetched and unpacked, the environment made on uv's own Python, the vLLM wheel fetched and checked, then
    given to uv with PyTorch's CUDA 13.0 build, then FlashInfer's kernels; the install put in use only once vLLM's
    files are found in it. Its lines for the answer."""
    say = log
    _gpu_checked(p, say)
    _room(p)
    folder = p.building(PIN)
    downloads = p.home / "downloads"
    archive = p.fetch(uv_source(), downloads, log=log, cancel=cancel)
    p.unpack(archive, folder / "uv" / "bin", log=log, cancel=cancel, strip=uv.strip_of(UV_FILE))
    program_uv = uv_in(folder)
    if not program_uv.is_file():
        raise download.DownloadError(f"{UV_FILE} holds no uv: nothing was installed")
    env = environment(p, folder)
    runner = p.stream_whole
    venv = uv.venv(program_uv, venv_in(folder), PYTHON, env=env, log=log, cancel=cancel, seed=True, timeout=VENV_S,
                   stream=runner)
    wheel = p.fetch(wheel_source(), downloads, log=log, cancel=cancel, timeout=WHEEL_S)
    say(f"{WHEEL} is checked against the size and sha256 pinned in this plugin. uv's line below, \"no sum pinned here "
        "checks it\", is true of what uv takes for it from PyPI and PyTorch's index (PyTorch, NVIDIA's CUDA runtime "
        "and the packages vLLM pins): those come over https as the indexes give them")
    uv.pip_install(program_uv, venv, str(wheel), env=env, log=log, cancel=cancel, extra=(f"--torch-backend={TORCH}",),
                   timeout=PACKAGES_S, stream=runner)
    info = venv / "lib" / f"python{PYTHON}" / "site-packages" / f"vllm-{VERSION}.dist-info"
    if not info.is_dir() or not vllm_in(folder).is_file():
        raise download.DownloadError(f"vLLM {VERSION} is not found in {venv} after uv's install: nothing is put in "
                                     "use")
    say("FlashInfer's kernels: `vllm download-kernels`, with this plugin's uv first on PATH")
    _run_step(p, [str(vllm_in(folder)), "download-kernels"], log, env=kernels_environment(p, env, folder),
              timeout=KERNELS_S, cancel=cancel, cwd=str(folder), what="vllm download-kernels")
    lines = [*p.adopt(PIN), f"vLLM {VERSION} in {venv}"]
    lines += [*_forget(downloads / "uv", p.home), *_forget(downloads / "pip", p.home), *_forget(wheel, p.home),
              *_forget(archive, p.home)]
    if p.mark_untracked():
        lines.append(f"usage statistics: off, and a do_not_track file in {p.home / 'config'} besides")
    lines.append(CHECKED)
    return lines


def remove_from(p) -> list[str]:
    """The uninstall's work: the install and what was downloaded for it (the base's), then vLLM's compile caches in
    home/cache; its models, its logs, its configuration folder and the instances stay."""
    lines = [*p.forget_install(), *p.forget_downloads()]
    cache = p.home / "cache"
    if os.path.lexists(cache):
        try:
            lines.append(f"removed its compile caches, {cache} ({size_words(download.remove_tree(cache, p.home))})")
        except (OSError, ValueError) as e:
            lines.append(f"{cache} could not be removed whole ({e}): what is left is removed by the next uninstall")
    lines.append(f"kept: its models in {p.home / 'models'}, its logs, your instances")
    lines.append("left outside this plugin's folder: what FlashInfer and Triton compiled into ~/.cache (flashinfer) "
                 "and ~/.triton, where they made any: yours to remove")
    return lines


# -- what this system lacks ------------------------------------------------------------------------------------------
TITLE = "On this system"
COLUMNS = [{"title": "What"}, {"title": "Here"}, {"title": "What it means"}]


def lacks(p) -> dict | None:
    """The table "On this system": what Windows, this Linux or WSL changes for vLLM, from files and kept readings
    alone (nothing run: nvidia-smi is only looked for, and read on the Models tab and inside the install)."""
    rows: list[list[str]] = []
    if p.system != "linux":
        rows.append(["vLLM", "Linux only", WINDOWS])
        rows.append(["A server inside WSL", "reached at 127.0.0.1",
                     "Windows reaches a WSL distribution's ports at its own localhost: add it as found (port 8000). "
                     "Other machines do not reach it unless WSL's networking is set to mirrored."])
        rows.append(["Install, Start, At boot, downloads", "the Linux platform's",
                     "the platform running inside that distribution does them on its own page"])
        return {"title": TITLE, "columns": COLUMNS, "rows": rows}
    here = runs_here(p)
    if here:
        rows.append(["vLLM", "not here", here])
    found = _gpu_command(p, p.out.which)
    if found:
        rows.append(["GPU", f"nvidia-smi at {found}",
                     "its card and its driver are read on the Models tab and when vLLM is installed (CUDA 13 needs "
                     f"driver {DRIVER} or newer)"])
    else:
        rows.append(["GPU", "nvidia-smi is not on this system", NO_GPU.format(why="nvidia-smi is not there")])
    if p.wsl:
        rows.append(["This Linux", f"WSL 2: {p.wsl}",
                     "the GPU is Windows' NVIDIA driver's, passed through: none is installed inside, and nvidia-smi "
                     "says nothing of what uses it. Windows reaches a server here at its own 127.0.0.1, where "
                     "Windows' vLLM plugin lists it as found."])
        rows.append(["Memory (WSL)", "half of the PC's by default",
                     "WSL gives Linux half of the PC's memory unless .wslconfig says more, and a model's files pass "
                     "through it while they load"])
    why = autostart.why_not("linux", systemd=p.systemd_runs(), wsl=p.wsl)
    kept = p.lasting()
    if why:
        rows.append(["Start at boot", "not here", why])
    elif kept:
        rows.append(["Start at boot", "refused for now", f"{kept} Start at boot needs its instances kept across a "
                                                         "restart."])
    else:
        rows.append(["Start at boot", "a systemd user unit", autostart.how("linux", p.wsl)])
    return {"title": TITLE, "columns": COLUMNS, "rows": rows}


def _gpu_command(p, which) -> str:
    """Where nvidia-smi is, looked for and never run (gpu.command with the plugin's own lookups)."""
    from liminal_libs.machines import gpu

    try:
        return gpu.command(which, p.here.exists)
    except (OSError, ValueError, TypeError):
        return ""


# the calls this module makes, by card (apis.py's names): tests/test_apis.py holds the cards to them
CALLS = {
    "uv": (f"GET {UV_FILE}", "uv venv", "uv pip install"),
    "vllm, the command": ("vllm download-kernels",),
    "The package indexes": (f"GET {WHEEL}",),
    "nvidia-smi": ("nvidia-smi --query-gpu",),
}
