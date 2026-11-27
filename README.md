# plugin-platform-vllm

vLLM for Liminal's platform: its environment installed on this Linux (a WSL 2 distribution included), a server per
model started and stopped here as a program the plugin owns, its models looked up, downloaded and deleted, instances
elsewhere reached by their address, and its usage statistics off.

The user's words (2026-11-16, in order): "claude i need 3 plugins for inference serving local models on the platform,
:: lama.cpp, ollama and vLLM, i also need 3 harness plugins for the platform :: OpenCode, Aider, and Continue"; "they
will be classified as AI plugins"; "all three plugins need to allow installation and configuration of their
respective code"; "also remote connection to instances if possible"; "the plugins manage the services, the app can be
started @ boot like a service, ports can be configured via the plugin, the plugin should report conflicts". And
(2026-11-17): "all plugins are middleware", "even for other plugins", "and then the app object code".

## What it is

A machine plugin of the platform (plugin API 2.2) built on liminal-libs 1.62.0's `ModelServer`
(`liminal_libs.machines.modelserver`), so it is drawn under the platform's AI heading in the Inference group
(`SECTION = "ai"`, `GROUP = "inference"`, `order = 512`; liminal-platform 0.31.0 draws that group, Cancel for its jobs
and the stop of its servers when the platform stops; on 0.30.0 it is listed under Machine plugins, shows no Cancel, and
stops its servers when it is detached and when the platform's process ends). Its icon is vLLM's own mark, the
two-coloured V (`ICON = "vllm"`, in liminal-libs' icons.js from 1.62.0).

As middleware it answers the standard interface every inference plugin answers (the base's hooks: its instances, their
starts and stops, their ports and conflicts, their keys, their start at boot, their models, a prompt to try, and
`serving` and `models_of`, which the harness plugins ask through the platform), and adds four hooks of its own:
`find`, `clear_found`, `pull` and `delete_model`. What it sits on (its External API) is vLLM's server and its command,
uv, Hugging Face's hf and Hub, the package indexes its install reads, nvidia-smi and systemd's user units.

**Valid wherever it serves anything**, which is everywhere: an instance elsewhere can always be added by its address.
What a system lacks is a fact and a refusal in words, never a reason to be invalid.

## Where it runs

vLLM runs on Linux alone: its makers support no Windows build.

- **Linux on x86-64 with glibc 2.28 or newer** (vLLM's wheels are manylinux_2_28), a WSL 2 distribution included: the
  plugin installs vLLM, starts a server per model and downloads models.
- **Windows**: nothing installs and nothing is started; instances are held by their address. A vLLM inside a WSL
  distribution answers at this PC's own 127.0.0.1:8000 through WSL's relay and is added as found (the base's
  "Answering on this machine" table offers it); the platform running inside that distribution installs and starts it
  on its own page. A platform on Windows never reaches into a WSL distribution from outside.
- WSL 1 (no Linux kernel), another processor (arm64) and a musl system are said in words, and only instances elsewhere
  are offered there.

Main's table **On this system** says what Windows, this Linux or WSL changes: on Windows that vLLM is Linux's and how
a server inside WSL is reached; on Linux where nvidia-smi is (looked for, never run for a status: the card and its
driver are read on the Models tab and inside the install), under WSL that the GPU is Windows' driver's and that WSL
gives Linux half of the PC's memory by default, and whether an instance can start at boot (systemd as the init, and a
login that keeps instances across a restart: on Linux today the platform's login keeps a pair only until the platform
restarts, so Start at boot is refused there until that is decided).

## Install, update, uninstall

A job the page confirms twice: its parts, its hosts, its size and its licence are said first, the licence is accepted
in a second confirmation, and Cancel stops it. Per user, unattended, with no administrator and no sudo, into the
plugin's own folder (`home`, `<the platform's folder>/ai/vllm`), laid out as every AI plugin's install is:

```
home/app/0.33.0/uv/bin/uv       uv 0.13.8, from its pinned archive
home/app/0.33.0/uv/python/      the CPython 3.12.16 uv downloads for the environment
home/app/0.33.0/venv/           the environment: bin/vllm, bin/hf, its packages
home/app/CURRENT                names the install in use, written once it is whole
home/downloads/                 the archives, uv's cache while an install runs (removed after a good one)
```

1. Refused in words before anything is downloaded: no NVIDIA card read by nvidia-smi; a driver older than 580 (CUDA
   13's own floor; under WSL it is Windows' driver, updated there); less than 31 GB free (the install's peak, below);
   a model being downloaded (Cancel it first).
2. uv's archive, `uv-x86_64-unknown-linux-gnu.tar.gz` of uv 0.13.8, from its GitHub release (sent on to GitHub's
   release-assets host), checked against its pinned size (16,855,069 bytes) and sha256, unpacked (its one folder left
   out).
3. `uv venv --python 3.12 --managed-python --no-project --no-config --seed` makes the environment on a Python of uv's
   own (from Astral's mirror first, GitHub's releases after a failure, checked by uv against the sum built into it).
4. The vLLM wheel, `vllm-0.33.0-cp38-abi3-manylinux_2_28_x86_64.whl`, fetched from PyPI's file host and checked
   against its pinned size (336,361,138 bytes) and sha256, then given to `uv pip install --torch-backend=cu130`: the
   release's own CUDA 13.0 build of PyTorch (not `auto`, which may choose cu132), with NVIDIA's CUDA 13 runtime and
   the packages vLLM pins.
5. `vllm download-kernels`, with the plugin's own uv first on PATH, so FlashInfer's installer runs that uv under the
   install's settings (its cache in the plugin's folder) rather than a uv of yours or the environment's pip; pip is
   still held to nothing of yours should it run (`PIP_CONFIG_FILE=/dev/null`, its cache in the plugin's folder, no
   version check). Without the kernels vLLM would fetch and compile them at its every start.
6. The install is put in use only once vLLM's files are found in it; its downloads and uv's cache are removed then.

Every command runs windowless with its whole environment made here: the platform's without uv's, pip's, Python's,
vLLM's, the Hub's and Transformers' own variables and without any pair of Liminal's, uv's settings over it (no
configuration file of yours or of a folder read, no Python of the system's used, and by uv's source nothing written
outside the install's folder, which a first real run is to confirm), vLLM's statistics and the Hub's telemetry off.

**What is checked against a sum pinned here**: uv's archive and the vLLM wheel. What uv and FlashInfer's installer take
from PyPI, PyTorch's index and FlashInfer's index comes over https as those indexes give it, and no sum pinned here
checks it: the install's words say so, and the plugin's line before uv's own says which of the two covers what.
**Its size**: its makers publish no total; the 40 files read from the makers' metadata already come to 6.1 GiB, so
"about 7.0 GB" is an estimate, said as one, and some 10 GB on disk. **Its room**: uv keeps each package in its cache and
copies it into the environment, and the cache goes only once the install is in use, so at the install's peak both lie
side by side: twice the 10 GB, half again (as what is not read is), beside the files fetched, which comes to the 31 GB
free asked for before anything is downloaded. Each step is given the time its bytes take at 2 Mbit/s, half again.

The hosts said before an install: github.com, release-assets.githubusercontent.com, releases.astral.sh, pypi.org,
files.pythonhosted.org, download.pytorch.org, download-r2.pytorch.org and flashinfer.ai.

**Update** is Install again once a newer plugin pins a newer vLLM; nothing looks for a newer release by itself.
**Uninstall** is asked twice: the install, its downloads and vLLM's compile caches (`home/cache`) are removed, which its
first confirmation says (each model's next first start compiles again); its models (`home/models`), its logs, its
configuration folder and your instances stay; what FlashInfer and Triton may have compiled into ~/.cache (flashinfer)
and ~/.triton is said as yours to remove. Install… and Uninstall… wait while a model is being downloaded: their buttons
say so, and an ask is refused in those words.

**A vllm of your own** on this Linux's PATH is found and used as it is to serve local instances (its version read from
its environment's files), and is never updated, replaced or removed from here. Its models are downloaded with the hf of
its environment: the one beside it, or, where it is a link into a tool's own environment (pipx's and `uv tool`'s
~/.local/bin/vllm), the one beside the program the link leads to.

## Instances and servers

An instance is a server: one run here (Linux), one found on this machine (started elsewhere: the one inside WSL, seen
from Windows), or another machine's, by its address (plain http to another machine asked twice). They are kept through
the platform's login as one JSON pair (`LIMINAL_AI_VLLM_INSTANCES`), each key as its own secret pair
(`LIMINAL_AI_VLLM_<INSTANCE>_KEY`). Ports are each instance's own, 8000 (vLLM's) by default, and every conflict is
reported before a start and in the status: a port held by another program (its name and pid; WSL's relay said as
such), another instance's, one of the four Liminal apps'.

One server serves one model. A local instance's settings, each a field of Add an instance… and Change…:

| Setting | Becomes | |
|---|---|---|
| Model | the model `vllm serve` loads | a repository downloaded here (org/name), or a folder's whole path |
| Name it answers to | `--served-model-name` | empty: the repository's last part in lower case; never with a slash |
| GPU memory share | `--gpu-memory-utilization` | 85% by default (vLLM's own is 92: the card is shared here), 10 to 98 |
| Context length | `--max-model-len` | empty: the model's own |
| Tool call parser | `--enable-auto-tool-choice --tool-call-parser` | empty: no tool calls, and no harness can act |

A server is started as a windowless child the plugin owns (or by its systemd user unit, when it starts at boot):

```
vllm serve <model> --host 127.0.0.1 --port <port> --served-model-name <name> --gpu-memory-utilization 0.85
           [--max-model-len N] [--enable-auto-tool-choice --tool-call-parser P] --disable-fastapi-docs
```

always with a host (vLLM's own default is every interface), `0.0.0.0` only when the instance is shared (asked twice,
and only with its key kept); offline (`HF_HUB_OFFLINE=1`: a start never downloads, so its model is downloaded on the
Models tab first); its usage statistics off (`VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK` and `VLLM_DO_NOT_TRACK` set to "1",
the only value that counts, and a `do_not_track` file in its configuration folder); its caches and its configuration in
the plugin's folder (`VLLM_CACHE_ROOT`, `VLLM_CONFIG_ROOT`, `HF_HOME`); its output unbuffered, so its log shows its
progress as it comes; its key by environment alone (`VLLM_API_KEY`), never on its command line. Never `--api-key`,
`--hf-token`, `--trust-remote-code`, `--enable-log-requests` or `VLLM_SERVER_DEV_MODE`. Sharing says what vLLM's key
does not guard: only the paths under /v1, /v2, /inference and /cohere are; among its other paths /invocations (the same
inference), /tokenize, /metrics, /pause, /abort_requests (which halt or end what others asked) and /update_weights
(which changes the model's weights) answer without it, as vLLM 0.33.0's security page lists them.

vLLM has no load or unload: Start and Stop are its load and unload. A start holds its share of the GPU's memory until
it stops, used or not, and a first start compiles for minutes before it answers (a start is "starting" for up to 15
minutes before it listens).

What it tells the harnesses (`serving`): the base's rows, a local instance's model said as the name its server answers
to, which is what a harness sends, never the repository it loads.

## Models

vLLM has no download, delete, load or unload over its API, so the plugin keeps a models folder of its own,
`home/models` (Hugging Face's layout under `hub/`), and its Models tab, after the base's (the instance's own model,
this machine's GPU, Try it…), shows:

- **Find a model**: a name typed (org/name) is looked up at the Hub's API before anything is downloaded: its card's
  licence and its gate (`GET /api/models/{repo}`) and its exact size (`GET /api/models/{repo}/treesize/main`, the
  Hub's documented size of a folder), with what fits this GPU. It needs nothing installed. A lookup is kept an hour,
  12 at most, newest first; Clear forgets them.
- **Download…** (a job, Cancel stops it, 6 hours at most): refused plainly before its first line where the plugin's
  folder (or its models folder, through a link) is on another system's drive, vLLM is not installed here, the model
  was not looked up, it is gated and no token is kept, or the folder has not the room; then asked a second time with its
  size, its files, its licence and where its words are, from the lookup alone. vLLM's own `hf download <repo> --quiet`
  downloads it from huggingface.co and the storage the Hub sends each file on to, started in the models folder (made
  first: a vllm of your own makes nothing of the plugin's folder), told its folder, its telemetry, its update check,
  its progress bars and the Hub's shared store of files off; its progress is said from the folder's bytes every 2 s.
  Cancelled, what came stays in the folder as hf's .incomplete files, and Delete… removes it. Turning the plugin off
  (or the platform stopping) cancels it too, whatever was asked meanwhile.
- **Downloaded here**: read from the folder itself, every minute at most: each repository's size (each file counted once
  through its links), what fits its share of the card, which instances serve it, Serve it… and Delete… (refused while a
  running server serves it, or with the folder on another system's drive). Serve it… opens Change… of the instance
  shown as its own Change… does, its port, its GPU share and its tool call parser its own, the model filled in, and the
  name it answers to and its context left empty, so they follow the new model (they can be typed there again); with no
  local instance shown it opens Add an instance… with the model filled in.
- For an instance elsewhere (found or remote): that it is not started, stopped, set up or given a model from here, and
  that whether it reports usage statistics is its own setting, which cannot be told from here.

**What fits**: a server takes its share of the card's memory when it starts and keeps it until it stops; a model's
weights must fit inside that share, and what is left is its context cache. vLLM also starts only while its whole share
is free, which the words say when other programs hold the card.

**The Hugging Face token** (Settings: `LIMINAL_AI_VLLM_HF_TOKEN`, optional) is for gated or private models. Where one is
kept it goes to huggingface.co with a lookup (as a bearer) and with a download (as `HF_TOKEN` to hf, never on a command
line), and to no server; where none is kept, hf is told to send none at all.

## What leaves this machine

Main's table **What leaves this machine** says it: vLLM's usage statistics (off for a server started here; a found or
remote one's are its own setting); Hugging Face, asked by Look up and Download only (a server is started offline), a
download's files coming from huggingface.co and the storage it sends each file on to, which it names per request
(us.aws.cdn.hf.co and cas-server.xethub.hf.co when this plugin was built); hf's own once-a-day ask for its list of agent
harnesses, which nothing but its offline mode switches off; NVIDIA's host,
which a vLLM without FlashInfer's kernels (a found install, perhaps) asks at its start; the install's sources, on your
click; and vLLM's API pages, off.

## Its interface (Internal API)

What it shares with the rest of the app, as the Internal API tab (liminal-libs 1.63.0) reads it by name:

- the standard hooks of a model server, the base's: `status`, `refresh`, `install`, `uninstall` (AiPlugin's), and
  `choose`, `add_instance`, `change_instance`, `remove_instance`, `set_key`, `forget_key`, `share`, `start`, `stop`,
  `boot`, `log_of`, `models`, `try_it`, `serving` and `models_of` (ModelServer's), of which `serving` and `models_of`
  are the services other plugins ask (`SERVICE_HOOKS`), and `serving` is answered here with the served names;
- its own: `find` (its page's alone since 0.1.3), `clear_found` (its page's alone since 0.1.2), `pull` (a job its
  user may cancel: `JOB_HOOKS`,
  `CANCEL_HOOKS`; held off while an install or an uninstall runs: `START_HOOKS`; and holding `install` and
  `uninstall` off while it runs, in its words) and `delete_model`;
- what it asks of other plugins: the base's, each other inference plugin's `serving`, for the ports their instances
  hold (`ASKS`);
- what it keeps through the login beside its key (`KEEPS`): its instances, and each instance's key as its own pair.

Who may ask them (0.1.1; the sweep after the independent review's finding PLT-H1, 2026-11-25): its own changes, `pull`
and `delete_model`, are the plugin's `PAGE_ONLY_HOOKS` (liminal-libs 1.66.0's word). Another plugin's ask of one is
refused, and liminal-platform 0.34.0 refuses one over HTTP unless its login shows that you are at the page. Before,
any program on this PC could ask them with two headers: a downloaded model's files deleted, or one downloaded with
its licence accepted for you. The base's changes are liminal-libs 1.99.0's to say (on `ModelServer`). Since 0.1.2
`clear_found` is the page's as well (the user, 2026-11-26: "Yes, closed by default"): it empties the lookups the
Models tab keeps. Since 0.1.3 `find` is the page's too (the user, 2026-11-26, of reads made with a key:
"Page-only"): it asks huggingface.co about a name of the asker's choosing, with your Hugging Face token where one is
kept. The base's reads and the two services are asked by anyone, as before. The platform's check
rests on its login's word that your browser is signed in, and a local login signs `secret` and `default` in with no
password: it does not stop a program on this PC that signs itself in.

## Its API

Eight cards (`apis.py`), each with its maker's pages (vLLM's under `/en/v0.33.0/`, the pinned release's), every part of
the API named with what the plugin does with it, and its calls, those it makes and others worth knowing:

- **vLLM's server API**: `GET /version`, `GET /v1/models`, `GET /health`, `POST /v1/chat/completions` (Try it…), and
  the rest of it (metrics, tokenize, completions, responses, Anthropic's messages, embeddings, invocations, its
  operational controls: pause, abort_requests, update_weights, sleep).
- **vllm, the command**: `vllm serve` and `vllm download-kernels`; its usage statistics and environment variables.
- **uv**: its pinned archive, `uv venv`, `uv pip install`.
- **hf, Hugging Face's command**: `hf download` (Download…); its cache and its switches.
- **Hugging Face Hub API**: a model's information and its size, for Look up; the storage it sends a download's files
  on to.
- **The package indexes**: PyPI (the wheel, fetched by the plugin), PyTorch's cu130 index, FlashInfer's index, the
  Python builds.
- **nvidia-smi**: `--query-gpu` for the GPU table, what fits and the install's driver check.
- **Start at sign-in**: the systemd user unit a start at boot is (`systemctl --user` enable, start, stop, disable,
  show); on Windows the same choice would be a scheduled task, which this plugin never makes.

`api_facts()` says what it learned, asking nothing: what each instance answered when last asked, the Hub's last answer
and the lookups kept, the install here, the pins. Every address was read on its maker's page on 2026-11-18
(`VERIFIED`); `test_every_address_on_its_cards_answers` asks each again when `LIMINAL_VENDOR_PAGES=1` is set.

## From the command line

```
python -m plugin_platform_vllm status          its Main, as JSON (nothing run or asked)
python -m plugin_platform_vllm serving         what it tells the other AI plugins
python -m plugin_platform_vllm models NAME     an instance asked now for its models
python -m plugin_platform_vllm launch NAME     a local instance's command as lines to paste (its key never in it)
```

Reads only: nothing is installed, started, downloaded or changed from here. The platform's page drives the hooks.

## Tests

No test starts a process, opens a socket, resolves a name or downloads anything: an autouse guard (`tests/conftest.py`)
fails a test that does, and the plugin is driven with stand-ins for its environment, its system, its folder, its clock,
its lookups, its socket table, its http, its downloads, its commands, nvidia-smi, the boot registrations and the
platform, so the suite reads alike on Windows, inside WSL and on a Linux of its own. `tests/data` holds the Hub's
answers as the build's figures read them (Qwen/Qwen3-0.6B) and vLLM's answers in the shapes its sources give.

- `test_contract.py`: the class contract, the AI section and the Inference group, the hook set, the jobs, the icon,
  the version and the floor, the Internal API's words, one run state across copies.
- `test_apis.py`: the cards sound; the calls they say it makes exactly its modules' `CALLS`; every host it names on a
  card; what the server's key does not guard; no outside address outside apis.py and release.py; what only a real run
  shows listed as such here; no line over 120 characters; facts that ask nothing.
- `test_release.py`: the pins against the figures read from the makers' release metadata (the only test that sees
  them: the others stand their sums in); what is offered on each system and why not; what is installed (this plugin's,
  a found one, none); the install over stand-ins (both pinned files checked, the commands in order with their whole
  environments, which sum covers what of the wheel); every refusal and failure, the room for the install's peak among
  them; a cancel; the uninstall and its words.
- `test_server.py`: the settings; the command line and the environment for each setting; the key by environment alone;
  every refusal; a start; what the harnesses are told; what an instance answers; what sharing and the Hub mean.
- `test_models.py`: lookups, downloads (refusals, another system's drive among them, the second confirmation from the
  lookup alone, hf's environment and the folder it is started in, a token kept and out of every line, a failure, a
  cancel, the plugin turned off, Install and Uninstall waiting, the progress, a vllm of yours through a link), the
  models folder, deletes, what fits.
- `test_page.py`: Main asking and running nothing; the two tables on each system; the Models tab, Serve it… as the page
  opens and sends it; every form its hook's arguments; no key or token in any answer; the command line.

```
PYTHONPATH=src python -m pytest -q -p no:cacheprovider
```

CI runs them on Ubuntu and Windows with Python 3.12 and 3.15 against liminal-libs' `release/0.2.0`: red until
liminal-libs 1.62.0 is pushed there, which is the user's to say.

## Not yet confirmed by a real run

Nothing was installed, started or downloaded while this plugin was built. What only a first real run shows, to be
tried by the user's own clicks on the Linux platform after landing (an install, a start, one small model):

- That GitHub still sends uv's release file on to release-assets.githubusercontent.com alone (a redirect to another host
  is refused, in words), and that uv 0.13.8 takes its CPython from releases.astral.sh or GitHub as its source says.
- That uv's own download of its Python writes nothing outside the install's folder (no link in ~/.local/bin, no entry
  anywhere else): that is read from uv's source alone (the figures' uv N5).
- That `uv pip install <the wheel's path> --torch-backend=cu130` resolves vLLM 0.33.0's requirements as the figures
  read them (torch 2.14.0+cu130 from PyTorch's index, NVIDIA's runtime from PyPI); the sizes, the time each step
  takes and the room the install takes on disk at its peak, uv's cache and the environment side by side (the 7.0 GB
  and the 10 GB are estimates; 31 GB free is asked for).
- The hosts a model's files come from: the Hub sends each file on to storage it names per request, us.aws.cdn.hf.co
  and cas-server.xethub.hf.co in the one answer the figures read.
- That FlashInfer's installer takes the plugin's uv from PATH (it does when the environment's pyvenv.cfg names uv), and
  which of its cu130 providers the kernels' shim requires (all six are counted).
- That vLLM 0.33.0 serves a model from the plugin's models folder offline (`HF_HUB_OFFLINE=1` with `HF_HOME` there), on
  this PC's RTX 5090 Laptop GPU and its driver 595.71 inside WSL, at 85% of the card; how long a first start compiles.
- That `hf download <repo> --quiet` prints only the snapshot's path, that `HF_HUB_DISABLE_SHARED_BLOBS=1` keeps every
  file inside its repository's folder, and whether a download cancelled and asked again goes on from its .incomplete
  files (hf's pages say only that they are left).
- That the Hub's model information answers with `cardData`, `gated` and `siblings` for the `expand` asked, and
  `treesize` for a gated model with a token; the shapes are the figures' recorded answers and the client's source.
- That a server's log shows its progress unbuffered, and that Stop (SIGTERM, then the end of its group) ends vLLM's
  engine processes with it.
- What FlashInfer and Triton write outside the plugin's folder at a start (~/.cache/flashinfer, ~/.triton), if
  anything, with the caches pointed into it.
- vLLM's usage statistics staying off: by its source only "1" switches them off, and three variables and the file are
  set; that nothing reaches stats.vllm.ai is for a real run to watch.

## Decisions it rests on

The design is the session's plans (A-inference 4.0 and 4.3, the foundation's section 4, the revisions, binding) with
the figures read from the makers' release metadata and their review. Where they differ from the plan, this plugin
follows the review: a lookup reads the Hub's API rather than `hf models info` (which prints `card_data`, never
`cardData`) and `hf download --dry-run` (a rounded size), so it works before vLLM is installed; the vLLM wheel is
fetched and checked against its pinned sum before uv is given it; FlashInfer's kernels are installed through the
plugin's own uv; the Hub's shared store of files is off, so a delete frees what it says; the user's token, where one is
kept, goes with a lookup as well as a download; and the hosts, the parts, the size and the time limits are the
figures'. A.12 does not apply here (no harness); A.13 (privacy defaults for servers) is met with three switches and a
file, and said where a found or remote server cannot be told.
