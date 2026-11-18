"""A vLLM server (server.py), through the base's hooks: its settings checked as they are typed; its command line and
its environment for each setting, its bind address shared and not, its key by environment alone and in no line to
paste, what is taken out of the platform's environment, every refusal; a start through the base, the statistics' file
made; and what an instance answers (`look`): vLLM serving its one model, something that is not vLLM, a key wanted,
its engine dead, a local server that runs and does not answer yet. Nothing is started: the children are stand-ins."""
from __future__ import annotations

import pytest

from liminal_libs import instances, mounts
from liminal_libs.machines import children
from liminal_libs.machines.endpoint import Endpoint
from liminal_libs.machines.modelserver import Instance
from plugin_platform_vllm import release, server

from conftest import KEY, data, make_install, make_model

REPO = "Qwen/Qwen3-0.6B"


def refusal(call) -> instances.Refusal:
    with pytest.raises(instances.Refusal) as caught:
        call()
    return caught.value


def setting(name: str):
    return next(s for s in server.SETTINGS if s.name == name)


def ready(world, **more):
    """A Linux plugin with vLLM installed and Qwen3-0.6B downloaded."""
    p = world.plugin(**more)
    make_install(p)
    make_model(p, REPO)
    return p


def local(p, name="default", port=None, **settings):
    p.add_instance(name, "local", None, port, False, settings.pop("model", REPO), settings.pop("served", None),
                   settings.pop("share", None), settings.pop("context", None), settings.pop("tools", None))
    return p.instance(name)


# -- its settings ----------------------------------------------------------------------------------------------------
def test_the_settings_are_vllms_main_ones_each_named_for_its_field():
    assert [s.name for s in server.SETTINGS] == ["model", "served", "share", "context", "tools"]
    assert setting("share").default == 85 and (setting("share").min, setting("share").max) == (10, 98)
    assert (setting("context").min, setting("context").max) == (1024, 1_048_576)


@pytest.mark.parametrize("name, typed, kept", [
    ("model", " Qwen/Qwen3-0.6B ", "Qwen/Qwen3-0.6B"), ("model", "/srv/models/qwen", "/srv/models/qwen"),
    ("served", "qwen3-small", "qwen3-small"), ("tools", "llama3_json", "llama3_json"),
    ("tools", "granite-20b-fc", "granite-20b-fc"), ("model", "", None)])
def test_a_setting_keeps_what_it_may_be(name, typed, kept):
    assert setting(name).clean(typed) == kept


@pytest.mark.parametrize("name, typed, words", [
    ("model", "qwen3", "org/name"), ("model", "Qwen/../etc", "org/name"), ("model", "a--b/c", "org/name"),
    ("served", "org/name", "no slash"), ("served", "two words", "no slash"), ("tools", "Hermes;rm", "parser"),
    ("share", 99, "from 10 to 98"), ("context", 512, "from 1,024")])
def test_a_setting_refuses_what_it_may_not_be(name, typed, words):
    with pytest.raises(instances.Refusal) as caught:
        setting(name).clean(typed)
    assert words in str(caught.value)


# -- the command line and the environment --------------------------------------------------------------------------
def test_a_local_server_is_started_with_its_model_offline_on_this_machine_alone(world):
    p = ready(world)
    launch = p.launch(local(p))
    assert launch.argv == (str(p.home / "app" / "0.33.0" / "venv" / "bin" / "vllm"), "serve", REPO, "--host",
                           "127.0.0.1", "--port", "8000", "--served-model-name", "qwen3-0.6b",
                           "--gpu-memory-utilization", "0.85", "--disable-fastapi-docs")
    env = launch.env
    assert {k: env[k] for k in ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "VLLM_DO_NOT_TRACK", "HF_HUB_OFFLINE",
                                "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_SHARED_BLOBS")} == dict.fromkeys(
        ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "VLLM_DO_NOT_TRACK", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
         "HF_HUB_DISABLE_SHARED_BLOBS"), "1")
    assert env["HF_HOME"] == str(p.home / "models") and env["VLLM_CACHE_ROOT"] == str(p.home / "cache")
    assert env["VLLM_CONFIG_ROOT"] == str(p.home / "config") and "VLLM_API_KEY" not in env
    assert launch.cwd == str(p.home) and launch.secret == ()
    assert set(server.DROP) <= set(launch.drop)
    for word in ("--api-key", "--hf-token", "--trust-remote-code", "--enable-log-requests"):
        assert word not in launch.argv


def test_each_setting_becomes_its_switch(world):
    p = ready(world)
    launch = p.launch(local(p, served="qwen-small", share=60, context=32768, tools="hermes"))
    words = list(launch.argv)
    assert words[words.index("--served-model-name") + 1] == "qwen-small"
    assert words[words.index("--gpu-memory-utilization") + 1] == "0.60"
    assert words[words.index("--max-model-len") + 1] == "32768"
    assert words[words.index("--tool-call-parser") - 1] == "--enable-auto-tool-choice" and "hermes" in words


def test_a_shared_server_listens_everywhere_with_its_key_by_environment_alone(world):
    p = ready(world)
    local(p)
    p.set_key("default", KEY)
    p.share("default", "yes", accept_share=True)
    instance = p.instance("default")
    launch = p.prepared(instance)
    words = list(launch.argv)
    assert words[words.index("--host") + 1] == "0.0.0.0"
    assert launch.env["VLLM_API_KEY"] == KEY and "VLLM_API_KEY" in launch.secret
    assert not any(KEY in w for w in (*launch.argv, launch.cwd))
    shown = children.shown(launch, "linux", base={})
    assert not any(KEY in line for line in shown) and any(children.PLACEHOLDER in line for line in shown)
    assert "LIMINAL_*" in launch.drop and "MASSIVE_API_KEY" in launch.drop  # every pair of Liminal's (dropped())


def test_nothing_of_the_platforms_environment_reconfigures_a_server(world):
    p = ready(world)
    whole = children.environment(p.prepared(local(p)), base=p.out.env, system="linux")
    for name in ("VLLM_PORT", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "TRANSFORMERS_CACHE", "PYTHONPATH",
                 "MASSIVE_API_KEY", "LIMINAL_AI_VLLM_INSTANCES", "LIMINAL_PLATFORM_DIR"):
        assert name not in whole, name
    assert whole["PATH"] == "/usr/local/bin:/usr/bin" and whole["PYTHONUNBUFFERED"] == "1"


def test_its_second_switch_for_statistics_is_made_at_a_start_and_not_by_a_read(world):
    p = ready(world)
    instance = local(p)
    p.prepared(instance, mark=False)
    assert not (p.home / "config" / "do_not_track").exists()
    answer = p.start("default")
    assert answer["ok"] and (p.home / "config" / "do_not_track").is_file()
    child = world.kids.made[-1]
    assert child.launch.argv[1] == "serve" and child.launch.env["HF_HUB_OFFLINE"] == "1"
    assert p.status()["running"] == "1 of 1"


def test_a_start_needs_vllm_installed(world):
    p = world.plugin()
    make_model(p, REPO)
    local(p)
    assert "vLLM is not installed here: Install… first" in refusal(lambda: p.start("default")).args[0]
    assert "vLLM is not installed here: Install… first" in refusal(lambda: p.launch(p.instance("default"))).args[0]
    assert world.kids.made == []


def test_a_start_refuses_a_model_not_set_not_downloaded_or_not_whole(world):
    p = world.plugin()
    make_install(p)
    p.add_instance("default", "local")
    assert "set default's model first (Change…)" in refusal(lambda: p.start("default")).args[0]
    local(p, "other", 8001, model="Org/Elsewhere-7B")
    assert "download Org/Elsewhere-7B first (Models)" in refusal(lambda: p.launch(p.instance("other"))).args[0]
    make_model(p, "Org/Half-1B", incomplete=True)
    local(p, "half", 8002, model="Org/Half-1B")
    assert "download is not whole" in refusal(lambda: p.launch(p.instance("half"))).args[0]


def test_a_folder_model_is_its_whole_path_on_this_systems_own_disk(world, tmp_path, monkeypatch):
    p = world.plugin()
    make_install(p)
    folder = tmp_path / "my-model"
    local(p, "mine", model=str(folder))
    assert "is not a folder here" in refusal(lambda: p.launch(p.instance("mine"))).args[0]
    folder.mkdir()
    launch = p.launch(p.instance("mine"))
    assert launch.argv[2] == str(folder) and launch.argv[launch.argv.index("--served-model-name") + 1] == "my-model"
    monkeypatch.setattr(mounts, "foreign", lambda path, *a, **k: True)
    assert "another system's drive" in refusal(lambda: p.launch(p.instance("mine"))).args[0]


def test_what_was_kept_otherwise_is_refused_at_its_start(world):
    p = ready(world)
    bad = Instance("odd", settings={"model": REPO, "served": "org/name", "share": 85})
    assert "holds a slash or a space" in refusal(lambda: p.launch(bad)).args[0]
    wide = Instance("wide", settings={"model": REPO, "share": 99})
    assert "10 to 98" in refusal(lambda: p.launch(wide)).args[0]


def test_on_windows_no_server_is_run_here(world):
    p = world.plugin("windows")
    assert refusal(lambda: p.add_instance("default", "local")).args[0].startswith("vLLM runs on Linux only")
    p.add_instance("wsl", "found", None, 8000)
    assert "it is started where it runs" in refusal(lambda: p.start("wsl")).args[0]


def test_harnesses_are_told_the_name_a_server_answers_to_never_its_repository(world):
    p = ready(world)
    local(p)
    local(p, "small", 8001, served="qwen-small")
    p.add_instance("box", "remote", "gpu-box:8000", None, True)
    rows = {r["name"]: r for r in p.serving()["instances"]}
    assert rows["default"]["model"] == "qwen3-0.6b" and rows["small"]["model"] == "qwen-small"
    assert rows["box"]["model"] == "" and p.serving("small")["instances"][0]["model"] == "qwen-small"
    assert p.serving()["native"] == "vllm" and world.transport.asked == [] and world.streamer.ran == []


# -- words -------------------------------------------------------------------------------------------------------------
def test_start_and_share_words_say_what_it_holds_and_what_its_key_does_not_guard(world):
    p = ready(world)
    instance = local(p, share=70)
    said = p.start_words(instance)
    assert f"It loads {REPO} at once and takes 70% of the GPU's memory" in said and "started offline" in said
    share = p.share_words(instance)
    assert "/v1, /v2, /inference and /cohere" in share and "/invocations (the same inference)" in share
    assert share.startswith("Every machine that reaches this one's port 8000")
    # what anyone who reaches the port can do besides asking it (vLLM 0.33.0's own security page names them)
    assert "/abort_requests" in share and "/update_weights (which changes the model's weights)" in share


def test_what_leaves_this_machine_is_said(world):
    rows = {r[0]: r for r in server.leaves(world.plugin())["rows"]}
    assert set(rows) == {"Usage statistics", "Hugging Face", "hf's own asks", "NVIDIA's kernels", "Install",
                         "Its API pages"}
    assert "stats.vllm.ai" in rows["Usage statistics"][2] and "edge.urm.nvidia.com" in rows["NVIDIA's kernels"][2]
    assert "with a lookup and a download alone" in rows["Hugging Face"][2]
    # a model's files come from the storage the Hub sends each one on to, named per request
    assert all(host in rows["Hugging Face"][2] for host in release.HUB_STORAGE) and release.HUB_STORAGE
    assert rows["Install"][1] == "on your click"
    assert {r[0]: r for r in server.leaves(world.plugin("windows"))["rows"]}["Install"][1] == "nothing installs here"


# -- what an instance answers ----------------------------------------------------------------------------------------
def answering(world, models=None, health=200):
    t = world.transport
    t.answer("GET", "/version", 200, data("vllm-version.json"))
    t.answer("GET", "/v1/models", 200, models if models is not None else data("vllm-models.json"))
    t.answer("GET", "/health", health, b"")


def at(p, instance) -> Endpoint:
    return p.endpoint(instance)


def test_a_vllm_answering_lists_its_one_model_and_not_its_adapters(world):
    p = ready(world)
    instance = local(p)
    answering(world)
    seen = p.look(at(p, instance), instance)
    assert seen.ok and seen.version == "0.33.0" and "it serves qwen3-0.6b" in seen.said
    (model,) = seen.models
    assert (model["id"], model["context"], model["loaded"], model["tools"]) == ("qwen3-0.6b", 40960, True, False)
    assert model["detail"] == f"{REPO} · 85% of the GPU held while it runs" and model["size"] == 726 + 4096
    assert seen.facts == {"version": "0.33.0", "statistics": "off"}
    assert [a["path"] for a in world.transport.asked] == ["/version", "/v1/models", "/health"]


def test_a_found_vllms_statistics_are_not_known_from_here(world):
    p = world.plugin("windows")
    p.add_instance("wsl", "found", None, 8000)
    instance = p.instance("wsl")
    answering(world)
    seen = p.look(at(p, instance), instance)
    assert seen.ok and seen.facts["statistics"].startswith("not known")
    assert seen.models[0]["size"] is None and seen.models[0]["tools"] is None


def test_what_answers_without_a_version_is_not_vllm(world):
    p = ready(world)
    instance = local(p)
    world.transport.answer("GET", "/version", 200, {"name": "something else"})
    seen = p.look(at(p, instance), instance)
    assert not seen.ok and "is not vLLM" in seen.said


def test_a_vllm_that_wants_its_key_says_so(world):
    p = ready(world)
    instance = local(p)
    world.transport.answer("GET", "/version", 200, data("vllm-version.json"))
    world.transport.answer("GET", "/v1/models", 401, {"error": "Unauthorized"})
    seen = p.look(at(p, instance), instance)
    assert not seen.ok and "it wants its key (Key…)" in seen.said and seen.version == "0.33.0"


def test_a_vllm_whose_engine_died_says_to_start_it_again(world):
    p = ready(world)
    instance = local(p)
    answering(world, health=503)
    seen = p.look(at(p, instance), instance)
    assert not seen.ok and "its engine has died: Stop, then Start" in seen.said and seen.facts["engine"] == "died"


def test_a_server_that_runs_and_does_not_answer_yet_is_said_so(world):
    p = ready(world)
    local(p)
    p.start("default")
    world.transport.silent.add(("GET", "/version"))
    instance = p.instance("default")
    assert p.look(at(p, instance), instance).said == server.NOT_YET
    page = p.models()
    assert "loads and compiles its model" in page["note"]
