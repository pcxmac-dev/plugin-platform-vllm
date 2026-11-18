"""vLLM's models (models.py): looked up at the Hub's API (found, gated, another licence, unknown, no answer, kept an
hour and 12 at most, cleared, the token sent only where one is kept); downloaded as a job with vLLM's hf (each plain
refusal before its first line, the second confirmation built from the lookup without an ask, hf's whole environment,
its progress, a failure, a cancel, the token in none of its lines, no thread left); the models folder read and kept;
deleted (refused while served or downloading); and what fits a server's share of the card."""
from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from liminal_libs import instances
from liminal_libs.machines import gpu
from liminal_libs.machines.ai import ACCEPT_LICENCE, HIDDEN
from plugin_platform_vllm import models

from conftest import TOKEN, Panel, data, make_install, make_model

REPO = "Qwen/Qwen3-0.6B"
GATED = "meta-llama/Llama-3.2-1B"


def refusal(call) -> instances.Refusal:
    with pytest.raises(instances.Refusal) as caught:
        call()
    return caught.value


def hub(world):
    t = world.transport
    t.answer("GET", f"/api/models/{REPO}", 200, data("hub-model.json"))
    t.answer("GET", f"/api/models/{REPO}/treesize/main", 200, data("hub-treesize.json"))
    t.answer("GET", f"/api/models/{GATED}", 200, data("hub-gated.json"))
    t.answer("GET", f"/api/models/{GATED}/treesize/main", 401, {"error": "Access to model is restricted"})
    t.answer("GET", "/api/models/someone/Odd-Model-7B", 200, data("hub-other.json"))
    t.answer("GET", "/api/models/someone/Odd-Model-7B/treesize/main", 200, {"path": "/", "size": 14_000_000_000})


def keep_token(p) -> None:
    p.login.kept["LIMINAL_AI_VLLM_HF_TOKEN"] = TOKEN


# -- looking a model up ----------------------------------------------------------------------------------------------
def test_a_model_looked_up_says_its_size_files_and_licence_and_is_kept(world):
    p = world.plugin()
    hub(world)
    answer = p.find(REPO)
    assert answer["ok"] is True and answer["said"] == f"{REPO}: 1.4 GB to download in 10 files; licence: apache-2.0"
    assert answer["lines"][0].startswith("a server takes 85% of the NVIDIA GeForce RTX 5090 Laptop GPU's memory")
    assert "the weights (1.4 GB) fit inside it" in answer["lines"][0] and answer["lines"][1] == "read at huggingface.co"
    ask = world.transport.asked[0]
    assert urlsplit(ask["url"]).hostname == "huggingface.co" and "Authorization" not in ask["headers"]
    assert parse_qs(urlsplit(ask["url"]).query) == {"expand": ["cardData", "gated", "siblings"]}
    (found,) = models.lookups(p)
    assert (found.model, found.size, found.files, found.licence, found.gated) == (REPO, 1519209243, 10, "apache-2.0",
                                                                                  False)
    assert found.page == "https:" + "//huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE"
    assert p._rt.last == REPO and world.streamer.ran == []


def test_a_name_typed_in_another_case_is_kept_as_the_hub_names_it(world):
    p = world.plugin()
    hub(world)
    world.transport.answer("GET", "/api/models/qwen/qwen3-0.6b", 200, data("hub-model.json"))
    assert p.find("qwen/qwen3-0.6b")["ok"] is True
    assert models.lookups(p)[0].model == REPO
    assert world.transport.asked[-1]["path"] == f"/api/models/{REPO}/treesize/main"


def test_a_gated_model_says_it_and_its_download_waits_for_a_token(world):
    p = world.plugin()
    make_install(p)
    hub(world)
    answer = p.find(GATED)
    assert answer["ok"] is True and "not said to download in 13 files; licence: llama3.2" in answer["said"]
    assert any("gated: its files need the Hugging Face token" in line for line in answer["lines"])
    found = models.lookup(p, GATED)
    assert found.gated and found.size is None and "private or gated" in found.why
    assert "it needs the Hugging Face token" in refusal(lambda: p.pull(GATED)).args[0]
    cell = models._find_table(p, None, "")["rows"][0][-1]
    assert cell["disabled"] and "no Hugging Face token is kept" in cell["note"]


def test_a_token_kept_goes_to_the_hub_as_a_bearer_and_into_no_answer(world):
    p = world.plugin()
    keep_token(p)
    hub(world)
    world.transport.answer("GET", f"/api/models/{GATED}/treesize/main", 200, {"path": "/", "size": 2_471_645_608})
    answer = p.find(GATED)
    assert all(a["headers"].get("Authorization") == f"Bearer {TOKEN}" for a in world.transport.asked)
    assert TOKEN not in json.dumps(answer) and models.lookup(p, GATED).size == 2_471_645_608


def test_another_licence_is_said_by_its_name_and_its_page(world):
    p = world.plugin()
    hub(world)
    p.find("someone/Odd-Model-7B")
    found = models.lookup(p, "someone/Odd-Model-7B")
    assert found.licence == "odd-community-licence"
    assert found.page == "https:" + "//huggingface.co/someone/Odd-Model-7B/blob/main/LICENSE.md"


@pytest.mark.parametrize("status, words", [(404, "knows no model by that name"), (429, "fewer requests"),
                                           (401, "private or gated")])
def test_a_model_the_hub_does_not_say_is_kept_with_why(world, status, words):
    p = world.plugin()
    world.transport.answer("GET", "/api/models/Org/Nothing", status, {"error": "no"})
    answer = p.find("Org/Nothing")
    assert answer["ok"] is False and words in answer["said"]
    assert words in models.lookup(p, "Org/Nothing").why


def test_no_answer_from_the_hub_is_said(world):
    p = world.plugin()
    world.transport.silent.add(("GET", "/api/models/Org/Nothing"))
    answer = p.find("Org/Nothing")
    assert answer["ok"] is False and "did not say its size or licence" in answer["said"]


def test_a_name_that_is_none_is_refused_before_anything_is_asked(world):
    p = world.plugin()
    assert "org/name" in refusal(lambda: p.find("qwen3")).args[0]
    assert world.transport.asked == []


def test_lookups_are_kept_an_hour_twelve_at_most_newest_first(world):
    p = world.plugin()
    for n in range(14):
        world.transport.answer("GET", f"/api/models/Org/M{n}", 200, {"id": f"Org/M{n}", "siblings": []})
        p.find(f"Org/M{n}")
    kept = [f.model for f in models.lookups(p)]
    assert len(kept) == 12 and kept[0] == "Org/M13" and "Org/M0" not in kept
    world.clock.now += 3601
    assert models.lookups(p) == []


def test_clear_forgets_the_lookups(world):
    p = world.plugin()
    hub(world)
    p.find(REPO)
    assert p.clear_found()["ok"] and models.lookups(p) == [] and p._rt.last == ""


# -- downloading -------------------------------------------------------------------------------------------------------
def looked_up(world, **more):
    p = world.plugin(**more)
    make_install(p)
    hub(world)
    p.find(REPO)
    return p


def test_a_download_is_refused_plainly_before_its_first_line(world):
    p = world.plugin()
    hub(world)
    assert "install vLLM first" in refusal(lambda: p.pull(REPO)).args[0]
    make_install(p)
    assert "look Org/Other-1B up first (Find a model)" in refusal(lambda: p.pull("Org/Other-1B")).args[0]
    p.find(REPO)
    world.free = 1 << 30
    assert "needs 1.4 GB" in refusal(lambda: p.pull(REPO)).args[0]
    world.free = 500 << 30
    p._rt.pulling = "Org/Busy"
    assert "one download at a time" in refusal(lambda: p.pull(REPO)).args[0]
    windows = world.plugin("windows")
    assert refusal(lambda: windows.pull(REPO)).args[0].startswith("vLLM runs on Linux only")
    assert world.streamer.ran == []


def test_its_second_confirmation_says_size_licence_and_room_from_the_lookup_alone(world):
    p = looked_up(world)
    asked, ran = len(world.transport.asked), len(world.ran)
    world.clock.now += 120  # (the GPU's reading is old now: it is not read again for the second confirmation)
    said = refusal(lambda: p.pull(REPO))
    assert said.accept == ACCEPT_LICENCE and len(world.transport.asked) == asked  # nothing asked again
    assert len(world.ran) == ran  # nothing run: it is said within the platform's one second
    words = said.args[0]
    assert words.startswith(f"{REPO}: 1.4 GB in 10 files from huggingface.co, into ")
    assert "(500 GB free). Licence: apache-2.0; its words are at https:" in words and "fit inside it" in words
    assert world.streamer.ran == []


def test_a_model_whose_lookup_failed_is_asked_as_one_downloaded_unseen(world):
    p = world.plugin()
    make_install(p)
    world.transport.answer("GET", "/api/models/Org/Unsaid", 503, {"error": "busy"})
    p.find("Org/Unsaid")
    assert "it would be downloaded unseen" in refusal(lambda: p.pull("Org/Unsaid")).args[0]


def test_the_download_runs_vllms_hf_with_its_whole_environment(world):
    p = looked_up(world)
    panel = Panel()

    def download(argv, env):
        assert p._rt.pulling == REPO and p._rt.job is panel  # a detach cancels it, as the page's Cancel does
        make_model(p, REPO)

    world.streamer.effects["hf download"] = download
    answer = p.pull(REPO, accept_licence=True, log=panel)
    assert answer["ok"] is True and answer["said"] == f"{REPO} is here (4.7 KB)"
    run = world.streamer.run_of("hf download")
    assert run["argv"][1:] == ["download", REPO, "--quiet"]
    assert run["argv"][0].endswith("/venv/bin/hf") or run["argv"][0].endswith("\\venv\\bin\\hf")
    env = run["env"]
    assert env["HF_HOME"] == str(p.home / "models") and env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_UPDATE_CHECK", "HF_HUB_DISABLE_SHARED_BLOBS",
                 "HF_HUB_DISABLE_PROGRESS_BARS", "DO_NOT_TRACK"):
        assert env[name] == "1", name
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VLLM_PORT", "PYTHONPATH", "MASSIVE_API_KEY",
                 "LIMINAL_PLATFORM_DIR", "TRANSFORMERS_CACHE"):
        assert name not in env, name
    assert run["timeout"] == models.PULL_S and panel.lines[0].startswith(f"{REPO} is downloaded from huggingface.co")
    assert p._rt.pulling == "" and p._rt.job is None and models.cached(p, REPO) is not None


def test_a_kept_token_goes_to_hf_by_environment_and_out_of_its_lines(world):
    p = looked_up(world)
    keep_token(p)
    world.streamer.lines["hf download"] = [f"using the token {TOKEN} for this download"]
    world.streamer.effects["hf download"] = lambda argv, env: make_model(p, REPO)
    panel = Panel()
    answer = p.pull(REPO, accept_licence=True, log=panel)
    env = world.streamer.run_of("hf download")["env"]
    assert env["HF_TOKEN"] == TOKEN and "HF_HUB_DISABLE_IMPLICIT_TOKEN" not in env
    assert TOKEN not in " ".join(world.streamer.run_of("hf download")["argv"])
    assert TOKEN not in " ".join(panel.lines) and f"using the token {HIDDEN}" in " ".join(panel.lines)
    assert TOKEN not in json.dumps(answer)


def test_a_download_that_fails_says_so(world):
    p = looked_up(world)
    world.streamer.codes["hf download"] = 1
    answer = p.pull(REPO, accept_licence=True, log=Panel())
    assert answer["ok"] is False and "hf ended with 1" in answer["said"] and p._rt.pulling == ""


def test_hf_ending_well_without_the_model_whole_is_said(world):
    p = looked_up(world)
    world.streamer.effects["hf download"] = lambda argv, env: make_model(p, REPO, incomplete=True)
    answer = p.pull(REPO, accept_licence=True, log=Panel())
    assert answer["ok"] is False and "is not whole" in answer["said"]


def test_a_cancelled_download_keeps_what_came_and_says_where(world):
    p = looked_up(world)
    world.streamer.cancel_at = "hf download"
    answer = p.pull(REPO, accept_licence=True, log=Panel())
    assert answer["ok"] is False and answer["said"].startswith(f"cancelled: what came of {REPO} stays in")
    assert p._rt.pulling == "" and p._rt.job is None


def test_its_progress_is_said_from_the_folders_bytes(world, monkeypatch):
    p = looked_up(world)
    monkeypatch.setattr(models, "EVERY_S", 0.01)
    panel = Panel()

    def download(argv, env):
        make_model(p, REPO)
        for _ in range(200):
            if any("of 1.4 GB" in line for line in panel.lines):
                return
            import time
            time.sleep(0.01)

    world.streamer.effects["hf download"] = download
    p.pull(REPO, accept_licence=True, log=panel)
    assert any(line.startswith(f"{REPO}: ") and "of 1.4 GB" in line for line in panel.lines)


# -- the models folder -------------------------------------------------------------------------------------------------
def test_the_models_folder_is_read_from_its_files_and_kept_a_minute(world):
    p = world.plugin()
    make_model(p, REPO)
    (entry,) = models.entries(p)
    assert (entry.repo, entry.size, entry.incomplete, entry.whole) == (REPO, 726 + 4096, False, True)
    assert entry.snapshot == "c1899de289a04d12100db370d81485cdf75e47ca"
    make_model(p, "Org/Later-1B", incomplete=True)
    assert [e.repo for e in models.entries(p)] == [REPO]  # the reading kept
    world.clock.now += 61
    later = {e.repo: e for e in models.entries(p)}
    assert set(later) == {REPO, "Org/Later-1B"} and later["Org/Later-1B"].incomplete


def test_a_file_two_links_show_is_counted_once(world):
    p = world.plugin()
    folder = make_model(p, REPO, {"model.safetensors": 1000})
    snapshot = next((folder / "snapshots").iterdir())
    if not (snapshot / "model.safetensors").is_symlink():
        pytest.skip("this system makes no links for a test")
    (snapshot / "copy.safetensors").symlink_to(next((folder / "blobs").iterdir()))
    assert models.entries(p, fresh=True)[0].size == 1000


# -- deleting ----------------------------------------------------------------------------------------------------------
def test_a_model_is_deleted_with_its_lock_files(world):
    p = world.plugin()
    make_install(p)
    folder = make_model(p, REPO)
    locks = p.home / "models" / "hub" / ".locks" / folder.name
    locks.mkdir(parents=True)
    (locks / "x.lock").write_text("", encoding="utf-8")
    p.add_instance("idle", "local", None, None, False, REPO)
    answer = p.delete_model(REPO)
    assert answer["ok"] is True and answer["said"].startswith(f"{REPO} is deleted from")
    assert "4.7 KB freed" in answer["said"] and not folder.exists() and not locks.exists()
    assert any("idle is set to serve it" in line for line in answer["lines"])
    assert models.cached(p, REPO) is None


def test_a_model_not_here_downloading_or_served_is_not_deleted(world):
    p = world.plugin()
    make_install(p)
    assert "is not downloaded here" in refusal(lambda: p.delete_model(REPO)).args[0]
    make_model(p, REPO)
    p._rt.pulling = REPO
    assert "Cancel it in the panel first" in refusal(lambda: p.delete_model(REPO)).args[0]
    p._rt.pulling = ""
    p.add_instance("default", "local", None, None, False, REPO)
    p.start("default")
    assert "stop default first: it serves Qwen/Qwen3-0.6B" in refusal(lambda: p.delete_model(REPO)).args[0]
    assert models.cached(p, REPO) is not None


# -- what fits ---------------------------------------------------------------------------------------------------------
def card(total_mib: int, free_mib: int) -> gpu.Gpus:
    return gpu.Gpus((gpu.Gpu(0, "RTX", total_mib << 20, (total_mib - free_mib) << 20, free_mib << 20, "595.71"),))


@pytest.mark.parametrize("size, gpus, share, words", [
    (4 << 30, card(24576, 23000), 85, "the weights (4.0 GB) fit inside it, and what is left is its context cache"),
    (22 << 30, card(24576, 23000), 85, "are larger than that share: vLLM would not start with it"),
    (4 << 30, card(24576, 8000), 85, "only 7.8 GB of it is free now, and vLLM starts only while its whole share"),
    (4 << 30, gpu.Gpus(why="nvidia-smi is not on this system"), 85, "no NVIDIA GPU is read here"),
    (None, card(24576, 23000), 85, "its size is not said"),
])
def test_what_fits_a_servers_share_is_said(size, gpus, share, words):
    assert words in models.fit_words(size, gpus, share)
    if size and gpus.cards:
        assert models.fit_words(size, gpus, share, "default").startswith("default takes 85% of the RTX's memory")
