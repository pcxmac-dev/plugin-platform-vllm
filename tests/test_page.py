"""What the page draws: Main asks and runs nothing (no http, no command, no nvidia-smi); its own tables ("What leaves
this machine", "On this system") on Windows, on Linux, inside WSL with and without systemd, without nvidia-smi and
through a login that keeps nothing across a restart; the Models tab's Find a model, Downloaded here and, for an
instance elsewhere, what is not done from here; every form's fields its hook's arguments in order and its words naming
real fields; a button that does not apply disabled with its note; no key or token in any answer; the command line."""
from __future__ import annotations

import inspect
import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout

from liminal_libs.apps.authorization import EnvironmentLogin
from liminal_libs.machines.modelserver import ACCEPT_PLAIN, ACCEPT_SHARE
from plugin_platform_vllm import __main__ as cli
from plugin_platform_vllm import models, release

from conftest import KEY, TOKEN, data, make_install, make_model

REPO = "Qwen/Qwen3-0.6B"


def table(page: dict, title: str) -> dict:
    return next(t for t in page["tables"] if t["title"] == title)


def rows(page: dict, title: str) -> dict:
    return {r[0]: r for r in table(page, title)["rows"]}


def ready(world, **more):
    p = world.plugin(**more)
    make_install(p)
    make_model(p, REPO)
    return p


# -- Main --------------------------------------------------------------------------------------------------------------
def test_main_asks_nothing_and_runs_nothing(world):
    p = ready(world)
    p.add_instance("default", "local", None, None, False, REPO)
    p.add_instance("gpu-box", "remote", "gpu-box:8000", None, True)
    p.start("default")
    out = p.status()
    assert out["valid"] is True and out["running"] == "1 of 1"
    assert world.transport.asked == [] and world.streamer.ran == [] and world.ran == []
    assert {t["title"] for t in out["tables"]} >= {"Instances", "What leaves this machine", "On this system"}
    assert out["pinned"] == "vLLM 0.33.0 (CUDA 13.0 wheels, PyTorch cu130), uv 0.13.8, CPython 3.12.16"


def test_on_windows_this_system_is_said_as_linuxs_part(world):
    out = world.plugin("windows").status()
    here = rows(out, "On this system")
    assert set(here) == {"vLLM", "A server inside WSL", "Install, Start, At boot, downloads"}
    assert "add it as found (port 8000)" in here["A server inside WSL"][2] and "pinned" not in out


def test_on_windows_the_vllm_inside_wsl_is_offered_as_found_through_the_relay(world):
    world.probe.listen(5120, 8000, "wslrelay.exe")
    out = world.plugin("windows").status()
    answering = table(out, "Answering on this machine")
    (row,) = answering["rows"]
    assert "WSL's relay (wslrelay.exe, pid 5120)" in row[1]
    assert row[2]["form"] == "ai-add" and row[2]["values"] == {"name": "wsl", "where": "found", "port": 8000}
    assert world.transport.asked == [] and world.ran == []


def test_inside_wsl_its_gpu_its_memory_and_its_start_at_boot_are_said(world):
    here = rows(world.plugin().status(), "On this system")
    assert here["GPU"][1] == "nvidia-smi at /usr/bin/nvidia-smi" and "WSL 2: Ubuntu" in here["This Linux"][1]
    assert "half of the PC's memory" in here["Memory (WSL)"][2] and here["Start at boot"][1] == "a systemd user unit"


def test_without_nvidia_smi_or_systemd_or_a_lasting_login_it_says_so(world):
    world.found.pop("nvidia-smi")
    p = world.plugin(systemd=False)
    here = rows(p.status(), "On this system")
    assert here["GPU"][1] == "nvidia-smi is not on this system" and "vLLM needs an NVIDIA GPU" in here["GPU"][2]
    assert here["Start at boot"][1] == "not here" and "/etc/wsl.conf" in here["Start at boot"][2]
    lasting = world.plugin(login=False)
    lasting.login = EnvironmentLogin(env={})
    here = rows(lasting.status(), "On this system")
    assert here["Start at boot"][1] == "refused for now" and "until the platform restarts" in here["Start at boot"][2]


def test_a_linux_on_its_own_says_no_wsl_rows(world):
    here = rows(world.plugin(wsl="").status(), "On this system")
    assert "This Linux" not in here and "Memory (WSL)" not in here


# -- the Models tab ----------------------------------------------------------------------------------------------------
def test_with_no_instance_the_models_tab_offers_find_and_what_is_downloaded(world):
    p = ready(world)
    page = p.models()
    titles = [t["title"] for t in page["tables"]]
    assert titles[-2:] == ["Find a model", "Downloaded here"]
    assert {f["id"] for f in page["forms"]} == {"model-find", "model-pull", "model-delete"}
    find = table(page, "Find a model")
    assert find["search"] == {"form": "model-find", "field": "model", "value": "", "placeholder": models.PLACEHOLDER}
    downloaded = table(page, "Downloaded here")
    (row,) = downloaded["rows"]
    assert row[0]["text"] == REPO and row[1] == "4.7 KB" and row[3] == "–"
    assert row[4]["form"] == "ai-add" and row[4]["values"] == {"where": "local", "model": REPO}
    assert row[5]["form"] == "model-delete" and not row[5].get("disabled")


def test_serve_it_changes_a_local_instance_shown_and_waits_while_it_runs(world):
    p = ready(world)
    p.add_instance("default", "local")
    row = table(p.models(), "Downloaded here")["rows"][0]
    assert row[4]["form"] == "ai-change" and not row[4].get("disabled")
    assert row[4]["values"] == {"name": "default", "port": 8000, "model": REPO, "served": None, "context": None}
    p.change_instance("default", None, None, False, REPO)
    row = table(p.models(), "Downloaded here")["rows"][0]
    assert row[4]["disabled"] and "default is set to serve it already" in row[4]["note"]
    make_model(p, "Org/Other-1B")
    p.start("default")
    rows_now = {r[0]["text"]: r for r in table(p.models(), "Downloaded here")["rows"]}
    assert rows_now["Org/Other-1B"][4]["disabled"] and "stop default first" in rows_now["Org/Other-1B"][4]["note"]
    row = rows_now[REPO]
    assert row[3] == "default (running)" and row[5]["disabled"] and "stop default first" in row[5]["note"]


def opened(form: dict, values: dict) -> dict:
    """A form as the platform's page opens it from a button (platform.js openForm): each field's value the button's,
    else the field's own, a choice's first otherwise."""
    out = {}
    for x in form["fields"]:
        v = values[x["name"]] if x["name"] in values else x.get("value")
        if v is None and x.get("type") == "choice" and x.get("choices"):
            v = x["choices"][0]["value"]
        out[x["name"]] = v
    return out


def sent(form: dict, values: dict, accepted=()) -> list:
    """The hook's arguments as the page sends them (platform.js argsOf, then JSON): an accept true only once accepted,
    a field not shown (its `when` not met) or left empty None, a number as a number (a whole one as an int)."""
    def shown(x) -> bool:
        when = x.get("when")
        if not isinstance(when, dict):
            return True
        return all(str(values.get(k) if values.get(k) is not None else "") in [str(v) for v in
                                                                              (w if isinstance(w, list) else [w])]
                   for k, w in when.items())

    args = []
    for x in form["fields"]:
        v = values.get(x["name"])
        if x.get("type") == "accept":
            args.append(x["name"] in accepted)
        elif not shown(x) or v is None or v == "":
            args.append(None)
        elif x.get("type") == "number":
            n = float(v)
            args.append(int(n) if n.is_integer() else n)
        else:
            args.append(v)
    return args


def test_serve_it_keeps_the_instances_own_port_and_lets_the_models_own_settings_follow(world):
    """Serve it… is Change… of the instance shown with the model filled in, as the page opens the form and sends it:
    its port, its share of the card and its tool call parser stay its own; the name it answers to and its context
    length are left empty, so they follow the new model (its own name and its own length)."""
    p = ready(world)
    make_model(p, "Org/Other-1B")
    p.add_instance("small", "local", None, 8001, False, REPO, "qwen-small", 60, 32768, "hermes")
    cell = next(r for r in table(p.models(), "Downloaded here")["rows"] if r[0]["text"] == "Org/Other-1B")[4]
    assert cell["form"] == "ai-change" and not cell.get("disabled") and "8001" in cell["note"]
    form = next(f for f in p.status()["forms"] if f["id"] == "ai-change")
    assert p.change_instance(*sent(form, opened(form, cell["values"])))["ok"] is True
    now = p.instance("small")
    assert now.port == 8001 and now.settings == {"model": "Org/Other-1B", "share": 60, "tools": "hermes"}
    argv = list(p.launch(now).argv)
    assert argv[argv.index("--port") + 1] == "8001" and argv[argv.index("--served-model-name") + 1] == "other-1b"
    assert "--max-model-len" not in argv and argv[argv.index("--tool-call-parser") + 1] == "hermes"


def test_a_download_is_offered_only_once_vllm_is_installed(world):
    p = world.plugin()
    world.transport.answer("GET", f"/api/models/{REPO}", 200, data("hub-model.json"))
    p.find(REPO)
    cell = table(p.models(), "Find a model")["rows"][0][-1]
    assert cell["form"] == "model-pull" and cell["disabled"] and "install vLLM first" in cell["note"]
    make_install(p)
    cell = table(p.models(), "Find a model")["rows"][0][-1]
    assert not cell.get("disabled") and cell["values"] == {"model": REPO}


def test_an_instance_elsewhere_says_what_is_not_done_from_here(world):
    p = world.plugin("windows")
    p.add_instance("wsl", "found", None, 8000)
    world.transport.answer("GET", "/version", 200, data("vllm-version.json"))
    world.transport.answer("GET", "/v1/models", 200, data("vllm-models.json"))
    world.transport.answer("GET", "/health", 200, b"")
    page = p.models()
    assert [t["title"] for t in page["tables"]][-1] == "wsl runs elsewhere"
    assert table(page, "wsl runs elsewhere")["note"] == models.ELSEWHERE
    assert rows(page, "wsl runs elsewhere")["Its model"][1] == "qwen3-0.6b"
    assert not [f for f in page["forms"] if f["id"].startswith("model-")]
    assert "Find a model" not in [t["title"] for t in page["tables"]]


# -- the forms ---------------------------------------------------------------------------------------------------------
def fields_of(form: dict) -> list[str]:
    return [f["name"] for f in form["fields"]]


def test_every_form_is_its_hooks_arguments_in_order_and_its_words_name_real_fields(world):
    p = ready(world)
    p.add_instance("default", "local", None, None, False, REPO)
    forms = [*p.status()["forms"], *p.models()["forms"]]
    assert {"model-find", "model-pull", "model-delete", "ai-add", "ai-change", "ai-start"} <= {f["id"] for f in forms}
    for form in forms:
        hook = getattr(p, form["hook"])
        wanted = [a for a in inspect.signature(hook).parameters if a not in ("log",)]
        given = fields_of(form)
        params = inspect.signature(hook).parameters
        if any(x.kind is inspect.Parameter.VAR_POSITIONAL for x in params.values()):
            head = [a for a in wanted if params[a].kind is not inspect.Parameter.VAR_POSITIONAL]
            assert given[:len(head)] == head, form["id"]
        else:
            assert given == wanted[:len(given)], form["id"]
        words = json.dumps(form.get("confirm") or {}) + " ".join(str(f.get("words", "")) for f in form["fields"])
        for name in re.findall(r"\{(\w+)\}", words):
            assert name in given, (form["id"], name)


def test_the_add_and_change_forms_carry_vllms_settings_by_name(world):
    p = ready(world)
    p.add_instance("default", "local")
    forms = {f["id"]: f for f in p.status()["forms"]}
    assert fields_of(forms["ai-add"])[-5:] == ["model", "served", "share", "context", "tools"]
    assert fields_of(forms["ai-add"])[:5] == ["name", "where", "address", "port", ACCEPT_PLAIN]
    assert fields_of(forms["ai-change"])[-5:] == ["model", "served", "share", "context", "tools"]
    assert next(f for f in forms["ai-share"]["fields"] if f["name"] == ACCEPT_SHARE)["type"] == "accept"


# -- no secret anywhere ----------------------------------------------------------------------------------------------
def test_no_key_or_token_is_in_any_answer(world):
    p = ready(world)
    p.login.kept["LIMINAL_AI_VLLM_HF_TOKEN"] = TOKEN
    p.add_instance("default", "local", None, None, False, REPO)
    p.set_key("default", KEY)
    world.transport.answer("GET", f"/api/models/{REPO}", 200, data("hub-model.json"))
    answers = [p.status(), p.models(), p.find(REPO), p.serving(), p.api_facts(), p.start("default"),
               p.log_of("default")]
    text = json.dumps(answers, default=str)
    assert KEY not in text and TOKEN not in text
    assert p.serving()["instances"][0]["key"] == "LIMINAL_AI_VLLM_DEFAULT_KEY"


# -- the command line --------------------------------------------------------------------------------------------------
def run(argv, p) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv, plugin=p)
    return code, out.getvalue(), err.getvalue()


def test_the_command_line_reads_and_never_shows_a_key(world):
    p = ready(world)
    p.add_instance("default", "local", None, None, False, REPO)
    p.set_key("default", KEY)
    code, out, _ = run(["status"], p)
    assert code == 0 and json.loads(out)["valid"] is True
    code, out, _ = run(["serving"], p)
    assert code == 0 and json.loads(out)["instances"][0]["name"] == "default"
    code, out, _ = run(["launch", "default"], p)
    assert code == 0 and KEY not in out and "<the key kept for it>" in out and "serve" in out
    assert not (p.home / "config" / "do_not_track").exists()  # a read leaves the plugin's folder as it was
    assert run(["install"], p)[0] == 2 and run(["launch", "nobody"], p)[0] == 1
    assert world.streamer.ran == [] and world.kids.made == []


def test_the_command_line_asks_an_instance_for_its_models(world):
    p = world.plugin("windows")
    p.add_instance("wsl", "found", None, 8000)
    world.transport.answer("GET", "/version", 200, data("vllm-version.json"))
    world.transport.answer("GET", "/v1/models", 200, data("vllm-models.json"))
    world.transport.answer("GET", "/health", 200, b"")
    code, out, _ = run(["models", "wsl"], p)
    assert code == 0 and json.loads(out)["models"] == [{"id": "qwen3-0.6b", "context": 40960, "tools": None}]
    assert release.VERSION == "0.33.0"
