"""What the plugin attaches to (plugin API 2.2): its cards are sound and more of each API is named than the plugin
uses; the calls the cards say it makes are exactly the calls its modules make (their CALLS); every host it names is on
a card; no outside address is written anywhere in the package but apis.py and release.py; its facts ask nothing; and,
with LIMINAL_VENDOR_PAGES=1 alone, every address on its cards answers (the only test that reaches the network)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import plugin_platform_vllm as vllm
from liminal_libs.sources import apis as A
from liminal_libs.sources.conformance import problems
from plugin_platform_vllm import apis as cards
from plugin_platform_vllm import models, release, server

SRC = Path(vllm.__file__).resolve().parent
ADDRESS = re.compile(r"[a-z][a-z0-9+.-]*://[A-Za-z0-9\[]")


def card(name: str) -> A.Api:
    return next(a for a in vllm.MACHINE.apis if a.name == name)


def test_its_cards_are_sound():
    p = vllm.MACHINE
    assert problems(p) == [] and A.problems(p.apis) == []
    assert [a.name for a in p.apis] == [cards.SERVER, cards.COMMAND, cards.UV, cards.HF, cards.HUB, cards.INDEXES,
                                        cards.NVIDIA, cards.BOOT]
    for a in p.apis:
        assert a.verified == cards.VERIFIED and a.docs.startswith("https://") and a.used, a.name
        assert all(c.area in {x.name for x in a.areas} for c in a.calls), a.name  # every call in one of its parts
        assert len(a.calls) > len(a.used) and len(a.areas) > len(a.covered), a.name  # more than the plugin uses
    assert all(link.url.startswith(cards.DOC) for link in card(cards.SERVER).links
               if link.url.startswith("https://docs.vllm.ai/"))  # the pinned release's pages, never /en/stable/


def test_the_cards_name_exactly_the_calls_its_modules_make():
    made: dict[str, set[str]] = {}
    for calls in (release.CALLS, server.CALLS, models.CALLS):
        for name, said in calls.items():
            made.setdefault(name, set()).update(said)
    claimed = {a.name: {c.name for c in a.used} for a in vllm.MACHINE.apis}
    assert made == claimed


def test_the_changes_are_marked_as_writes_and_none_costs():
    writes = {(a.name, c.name) for a in vllm.MACHINE.apis for c in a.used if c.writes}
    assert writes == {(cards.COMMAND, "vllm serve"), (cards.COMMAND, "vllm download-kernels"),
                      (cards.UV, "uv venv"), (cards.UV, "uv pip install"), (cards.HF, "hf download"),
                      *((cards.BOOT, c) for c in ("systemctl --user enable", "systemctl --user start",
                                                  "systemctl --user stop", "systemctl --user disable --now",
                                                  "systemctl --user reset-failed"))}
    assert not any(c.costs for a in vllm.MACHINE.apis for c in a.calls)


def test_every_host_the_package_names_is_on_a_card():
    """The hosts said before an install, the Hub's, and the two vLLM reaches by itself unless told not to (its
    statistics' server and NVIDIA's, said in the page's words)."""
    on_cards = " ".join(" ".join([a.base, a.about, *(x.url for x in a.links), *(x.docs for x in a.areas),
                                  *(c.docs for c in a.calls)]) for a in vllm.MACHINE.apis)
    named = {*release.HOSTS, *release.ASSET_HOSTS, urlsplit(release.HUB).hostname, *release.HUB_STORAGE,
             "stats.vllm.ai", "edge.urm.nvidia.com"}
    assert all(host in on_cards for host in named), [h for h in named if h not in on_cards]
    for source in (release.uv_source(), release.wheel_source()):
        assert urlsplit(source.url).hostname in release.HOSTS and set(source.hosts) <= set(release.HOSTS)


def test_no_outside_address_is_written_but_in_apis_and_release():
    for path in sorted(SRC.glob("*.py")):
        if path.name in ("apis.py", "release.py"):
            continue
        assert not ADDRESS.search(path.read_text(encoding="utf-8")), path.name


def test_the_server_card_says_what_its_key_does_not_guard():
    auth = card(cards.SERVER).auth
    assert "/v1, /v2, /inference and /cohere" in auth
    assert all(path in auth for path in ("/invocations", "/pause", "/abort_requests", "/update_weights"))
    calls = {c.name: c for c in card(cards.SERVER).calls}
    assert calls["POST /update_weights"].writes and calls["POST /abort_requests"].writes
    assert not calls["POST /update_weights"].used and not calls["POST /abort_requests"].used


def test_the_readme_says_as_unconfirmed_what_only_a_real_run_shows():
    """What rests on the makers' sources or on one answer read is listed under "Not yet confirmed by a real run", not
    stated as fact: what uv writes outside the install's folder (uv's source alone: figures/uv.md N5), the hosts a
    model's files come from (the Hub names them per request: figures/vllm.md Not read 7) and the install's peak on
    disk. The 40 rows of the figures are the files read, not the largest."""
    text = (SRC.parent.parent / "README.md").read_text(encoding="utf-8")
    unconfirmed = text.split("## Not yet confirmed by a real run", 1)[1].split("\n## ", 1)[0]
    for said in ("writes nothing outside the install's folder", *release.HUB_STORAGE, "at its peak"):
        assert said in unconfirmed, said
    assert "40 largest files" not in text and "the 40 files read" in text


def test_no_line_is_longer_than_120_characters():
    root = SRC.parent.parent
    for path in [*root.glob("src/**/*.py"), *root.glob("tests/*.py"), *root.glob("*.md"), root / "pyproject.toml",
                 root / ".github" / "workflows" / "ci.yml"]:
        long = [n for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if len(line) > 120]
        assert not long, f"{path.name}: lines {long}"


def test_its_facts_say_what_it_learned_and_ask_nothing(world):
    p = world.plugin()
    assert set(p.api_facts()) == {cards.UV}  # nothing read yet, nothing asked
    before = (len(world.transport.asked), len(world.streamer.ran), len(world.ran))
    facts = A.facts_of(p)
    assert (len(world.transport.asked), len(world.streamer.ran), len(world.ran)) == before
    assert facts[cards.UV] == {"Pinned": f"uv {release.UV}, {release.PYTHON_SAID}"}


@pytest.mark.skipif(os.environ.get("LIMINAL_VENDOR_PAGES") != "1", reason="reaches the makers' pages: "
                                                                          "LIMINAL_VENDOR_PAGES=1")
def test_every_address_on_its_cards_answers(monkeypatch):
    monkeypatch.undo()  # this test alone reaches the network (the guard refuses it to every other)
    assert A.dead_links(vllm.MACHINE.apis) == []
