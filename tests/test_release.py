"""What Install brings and what is installed (release.py), through the base's hooks as the page asks them: what is
offered on each system and why not; what an install of this plugin's, a found one and none look like (files looked at
only); the install itself over stand-ins (the two pinned files fetched and checked, uv's archive unpacked, uv's two
commands and vLLM's kernels run in order with their whole environments, the install put in use, its downloads let go);
every refusal and failure in its words, the half-built folder removed; a cancel; the uninstall."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from liminal_libs import instances
from liminal_libs.machines.ai import ACCEPT_LICENCE, ACCEPT_REMOVAL
from plugin_platform_vllm import release

from conftest import Panel, install_effects, make_install


def refusal(call) -> instances.Refusal:
    with pytest.raises(instances.Refusal) as caught:
        call()
    return caught.value


# -- what is offered where ---------------------------------------------------------------------------------------------
def test_nothing_installs_on_windows_and_it_says_why(world):
    p = world.plugin("windows")
    assert p.package() is None and p.installed() is None
    assert p.runs_here() == release.WINDOWS and "Linux only" in p.runs_here()
    assert refusal(lambda: p.install(True)).args[0] == release.WINDOWS
    out = p.status()
    assert out["valid"] is True and out["installed"].startswith("not installed: vLLM runs on Linux only")
    assert not [f for f in out["forms"] if f["id"] == "ai-install"]


def test_linux_on_x86_64_with_glibc_is_offered_the_pinned_install(world):
    p = world.plugin()
    pkg = p.package()
    assert (pkg.title, pkg.version, pkg.pin, pkg.size) == ("vLLM", "0.33.0", "0.33.0", 7 << 30)
    assert pkg.hosts == release.HOSTS and "releases.astral.sh" in pkg.hosts and "download-r2.pytorch.org" in pkg.hosts
    assert pkg.licence.startswith("Apache-2.0, vLLM's own.") and "NVIDIA's own proprietary terms" in pkg.licence
    assert "the size said is an estimate" in pkg.parts and "CPython 3.12.16" in pkg.parts
    assert pkg.checked == release.CHECKED and "no sum pinned here checks it" in pkg.checked
    assert str(p.home / "models") in pkg.keeps
    form = next(f for f in p.status()["forms"] if f["id"] == "ai-install")
    assert form["job"] is True and "about 7.0 GB" in form["confirm"]["words"]
    assert release.CHECKED in form["confirm"]["words"] and form["fields"][0]["name"] == ACCEPT_LICENCE


@pytest.mark.parametrize("given, words", [
    ({"machine": "aarch64"}, "x86-64 only, and this machine is aarch64"),
    ({"release_": "4.4.0-19041-Microsoft"}, "WSL 1"),
    ({"libc": ("musl", "1.2.5")}, "musl"),
    ({"libc": ("glibc", "2.27")}, "glibc 2.28 or newer (manylinux_2_28), and this Linux has glibc 2.27"),
])
def test_a_linux_vllm_cannot_run_on_is_told_in_words(world, given, words):
    p = world.plugin(**given)
    assert words in p.runs_here()
    assert words in refusal(lambda: p.install(True)).args[0]
    if "machine" in given:
        assert p.package() is None


def test_alpine_is_told_by_its_file(world):
    world.files.add("/etc/alpine-release")
    assert world.plugin().runs_here() == release.MUSL


def test_a_c_library_python_cannot_name_is_no_reason_to_refuse(world):
    assert world.plugin(libc=("", "")).runs_here() == ""


# -- what is installed -------------------------------------------------------------------------------------------------
def test_nothing_installed_and_no_vllm_on_path(world):
    assert world.plugin().installed() is None


def test_this_plugins_install_is_the_folder_current_names(world):
    p = world.plugin()
    folder = make_install(p)
    have = p.installed()
    assert (have.version, have.how, Path(have.path)) == ("0.33.0", "plugin", folder / "venv" / "bin" / "vllm")
    assert release.hf_of(have) == folder / "venv" / "bin" / "hf"
    out = p.status()
    assert out["installed"].startswith("0.33.0, installed by this plugin in")
    assert not [f for f in out["forms"] if f["id"] == "ai-install"]  # the pinned install is the one in use
    assert world.ran == [] and world.streamer.ran == []  # files looked at: nothing run


def test_current_naming_a_folder_without_vllm_is_no_install(world):
    p = world.plugin()
    folder = make_install(p)
    (folder / "venv" / "bin" / "vllm").unlink()
    world.found["vllm"] = "/home/someone/.venv/bin/vllm"  # (a found one is not looked for while CURRENT names one)
    assert p.installed() is None


def test_a_vllm_of_the_users_own_is_found_and_its_version_read_from_its_files(world, tmp_path):
    venv = tmp_path / "users-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "vllm").write_text("", encoding="utf-8")
    (venv / "lib" / "python3.12" / "site-packages" / "vllm-0.32.1.dist-info").mkdir(parents=True)
    world.found["vllm"] = str(venv / "bin" / "vllm")
    p = world.plugin()
    have = p.installed()
    assert (have.version, have.how, have.note) == ("0.32.1", "found", release.FOUND_NOTE)
    assert "your own install: it is used as it is" in refusal(lambda: p.install(True)).args[0]
    assert world.ran == [] and world.streamer.ran == []


# -- the install -------------------------------------------------------------------------------------------------------
def install(world, p):
    install_effects(world.streamer)
    panel = Panel()
    return p.install(accept_licence=True, log=panel), panel


def test_the_install_is_asked_twice_its_licence_first(world):
    p = world.plugin()
    said = refusal(lambda: p.install())
    assert said.accept == ACCEPT_LICENCE and world.opener.asked == [] and world.ran == []


def test_the_install_fetches_checks_and_runs_its_steps_in_order(world):
    p = world.plugin()
    answer, panel = install(world, p)
    assert answer["ok"] is True, answer
    assert answer["said"].startswith("vLLM 0.33.0 installed in")
    assert [u for u, _ in world.opener.asked] == [release.UV_RELEASE + release.UV_FILE, release.WHEEL_URL]
    assert world.streamer.keys() == ["uv venv", "uv pip", "vllm download-kernels"]
    assert world.ran and world.ran[0][0].endswith("nvidia-smi")  # the driver read once, inside the job
    folder = p.home / "app" / "0.33.0"
    assert (p.home / "app" / "CURRENT").read_text(encoding="utf-8").strip() == "0.33.0"
    assert (folder / "uv" / "bin" / "uv").is_file() and p.installed().how == "plugin"
    venv = world.streamer.run_of("uv venv")
    assert venv["argv"][1:] == ["venv", "--python", "3.12", "--managed-python", "--no-project", "--no-config",
                                "--seed", str(folder / "venv")]
    pip = world.streamer.run_of("uv pip")
    assert pip["argv"][-2:] == ["--torch-backend=cu130", str(p.home / "downloads" / release.WHEEL)]
    assert pip["timeout"] == release.PACKAGES_S >= release.PACKAGES_BYTES / release.RATE
    assert not (p.home / "downloads" / release.WHEEL).exists() and not (p.home / "downloads" / release.UV_FILE).exists()
    assert (p.home / "config" / "do_not_track").is_file()
    assert any("checked against the sha256 pinned in this plugin" in line for line in panel.lines)
    assert release.CHECKED in answer["lines"]


def test_every_command_of_the_install_runs_with_nothing_of_the_users_or_liminals(world):
    p = world.plugin()
    install(world, p)
    for run in world.streamer.ran:
        env = run["env"]
        assert "MASSIVE_API_KEY" not in env and not [k for k in env if k.startswith("LIMINAL_")], run["key"]
        assert env.get("UV_INDEX_URL") is None and env.get("PIP_INDEX_URL") is None and "PYTHONPATH" not in env
        assert "HF_TOKEN" not in env and "HUGGING_FACE_HUB_TOKEN" not in env and "VLLM_PORT" not in env
        assert env["UV_NO_CONFIG"] == "1" and env["UV_CACHE_DIR"] == str(p.home / "downloads" / "uv")
        assert env["UV_PYTHON_INSTALL_DIR"] == str(p.home / "app" / "0.33.0" / "uv" / "python")
        assert env["VLLM_NO_USAGE_STATS"] == "1" and env["DO_NOT_TRACK"] == "1"
    kernels = world.streamer.run_of("vllm download-kernels")["env"]
    assert kernels["PATH"].startswith(str(p.home / "app" / "0.33.0" / "uv" / "bin") + ":")  # its own uv first
    assert kernels["PIP_CONFIG_FILE"] == "/dev/null" and kernels["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"
    assert kernels["PIP_CACHE_DIR"] == str(p.home / "downloads" / "pip")


@pytest.mark.parametrize("gpu, words", [
    (None, "vLLM needs an NVIDIA GPU: nvidia-smi reads none here"),
    ("0, NVIDIA GeForce RTX 4090, 24564, 1000, 23564, 575.57\n", "need NVIDIA's driver 580 or newer; this one is "
                                                                   "575.57 (it is Windows' driver: update it there)"),
])
def test_no_card_or_an_old_driver_ends_the_install_in_words(world, gpu, words):
    world.gpu = gpu
    p = world.plugin()
    answer, _ = install(world, p)
    assert answer["ok"] is False and words in answer["said"]
    assert world.opener.asked == [] and world.streamer.ran == [] and p.installed() is None


def test_too_little_room_ends_the_install_in_words(world):
    world.free = 5 << 30
    p = world.plugin()
    answer, _ = install(world, p)
    assert answer["ok"] is False and "needs about 20.0 GB free" in answer["said"] and world.opener.asked == []


def test_a_wrong_sum_is_refused_and_nothing_is_put_in_use(world, monkeypatch):
    monkeypatch.setattr(release, "UV_SHA256", "0" * 64)
    p = world.plugin()
    answer, _ = install(world, p)
    assert answer["ok"] is False and "not installed" in answer["said"]
    assert world.streamer.ran == [] and not (p.home / "app" / "CURRENT").exists()
    assert not (p.home / "app" / "0.33.0").exists()  # the half-built folder removed


def test_a_command_that_fails_ends_it_and_removes_the_half_built_folder(world):
    world.streamer.codes["uv pip"] = 2
    world.streamer.lines["uv pip"] = ["error: no solution found when resolving dependencies"]
    p = world.plugin()
    answer, panel = install(world, p)
    assert answer["ok"] is False and "`uv pip install` ended with 2" in answer["said"]
    assert "no solution found" in answer["said"] and "error: no solution found" in " ".join(panel.lines)
    assert not (p.home / "app" / "0.33.0").exists() and p.installed() is None
    assert (p.home / "downloads" / release.WHEEL).is_file()  # kept for the next try


def test_the_kernels_step_failing_ends_it_in_words(world):
    world.streamer.codes["vllm download-kernels"] = 1
    p = world.plugin()
    answer, _ = install(world, p)
    assert answer["ok"] is False and "vllm download-kernels ended with 1" in answer["said"]
    assert not (p.home / "app" / "CURRENT").exists()


def test_a_cancel_keeps_what_was_downloaded_and_installs_nothing(world):
    world.streamer.cancel_at = "vllm download-kernels"
    p = world.plugin()
    answer, _ = install(world, p)
    assert answer["ok"] is False and answer["said"].startswith("cancelled: nothing was installed")
    assert not (p.home / "app" / "0.33.0").exists() and (p.home / "downloads" / release.UV_FILE).is_file()


def test_vllm_not_found_after_uvs_install_puts_nothing_in_use(world):
    p = world.plugin()
    install_effects(world.streamer)
    world.streamer.effects.pop("uv pip")
    answer = p.install(accept_licence=True, log=Panel())
    assert answer["ok"] is False and "is not found in" in answer["said"]
    assert not (p.home / "app" / "CURRENT").exists()


def test_the_time_given_each_step_holds_its_bytes_at_2_mbit(world):
    for seconds, size in ((release.PACKAGES_S, release.PACKAGES_BYTES), (release.KERNELS_S, release.KERNELS_BYTES),
                          (release.WHEEL_S, 336_361_138)):
        assert seconds >= size / release.RATE and seconds % 600 == 0
    assert release.seconds_for(1) == 600.0 and release.READ_BYTES < release.ABOUT


# -- the uninstall -----------------------------------------------------------------------------------------------------
def test_the_uninstall_is_asked_twice_and_keeps_the_models(world):
    p = world.plugin()
    make_install(p)
    (p.home / "cache" / "torch_compile_cache").mkdir(parents=True)
    (p.home / "cache" / "torch_compile_cache" / "x").write_bytes(b"x" * 10)
    (p.home / "models" / "hub").mkdir(parents=True)
    (p.home / "downloads").mkdir()
    (p.home / "downloads" / release.UV_FILE).write_bytes(b"left")
    assert refusal(lambda: p.uninstall()).accept == ACCEPT_REMOVAL
    answer = p.uninstall(accept_removal=True)
    assert answer["ok"] is True, answer
    assert not (p.home / "app").exists() and not (p.home / "downloads").exists() and not (p.home / "cache").exists()
    assert (p.home / "models" / "hub").is_dir()
    assert any("~/.cache (flashinfer)" in line for line in answer["lines"])


def test_a_found_install_is_never_removed_from_here(world, tmp_path):
    world.found["vllm"] = str(tmp_path / "bin" / "vllm")
    p = world.plugin()
    assert "your own install: it is never removed from here" in refusal(lambda: p.uninstall(True)).args[0]
    assert os.path.exists(tmp_path) and world.streamer.ran == []
