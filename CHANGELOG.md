# Changelog

## 0.1.3 (2026-11-26)

Its lookup at the Hub is asked only from the page too: Liminal's complete review (Monday-list item 14, finding P2-1)
and the user's word of 2026-11-26 for reads made with a key or rights, "Page-only".

- **`find` is page-only** (`PAGE_ONLY_HOOKS`, beside `pull`, `delete_model` and `clear_found`; no longer in
  `READ_HOOKS`). It asks huggingface.co about a repository named by the asker (`/api/models/<repo>` and its
  `/treesize/main`), with your Hugging Face token where one is kept. Until now any plugin, and any program on this
  machine through the platform, could make it ask about a model of its choosing under your token, with no click.
  Another plugin's ask and an ask that names no one are refused (403) in words before anything is sent, and
  liminal-platform asks its login whether you are at the page (401 otherwise). The Models tab's search asks it as the
  page, as before.
- The model server's reads and its two services (`serving`, `models_of`) stay as they were.

Tests: a lookup asked by another plugin and by no one is refused, the Hub is not asked and nothing is kept; the page's
lookup is made with the token as a bearer. They fail when `find` is put back in `READ_HOOKS`. No new requirement.

## 0.1.2 (2026-11-26)

The lookups forgotten are asked only from the page too. The user, 2026-11-26: "Yes, closed by default" (liminal-libs
1.107.0: a hook a plugin declares for no one is its page's alone).

- **`clear_found` is page-only** (`PAGE_ONLY_HOOKS`, beside `pull` and `delete_model`). It empties the lookups the
  Models tab keeps: a choice of the person at the page. Until now any plugin, and any program on this machine through
  the platform, could ask it. Another plugin's ask and an ask that names no one are refused (403) in words, and
  liminal-platform asks its login whether you are at the page (401 otherwise).
- `find` stays a read anyone here may ask (`READ_HOOKS`), and the model server's two services stay other plugins'.
- Every hook now says who may ask it, so the library's `conformance.warnings` is empty.

Tests: the lookups refused to be forgotten for another plugin and for no one (they are kept), and forgotten for the
page; a test that no hook is left undeclared. They fail when `clear_found` is taken out of `PAGE_ONLY_HOOKS`, on
liminal-libs 1.106.0 and on 1.107.0 alike. No new requirement: the word is liminal-libs 1.66.0's.

## 0.1.1 (2026-11-25)

Its own changes are asked only from the page (`PAGE_ONLY_HOOKS`, liminal-libs 1.66.0's word): the independent review's
finding PLT-H1, the sweep of every plugin's hooks that followed it, and the review of that sweep (2026-11-25). The
user, 2026-11-25, chose "Plugin releases": each plugin says which of its hooks only its page asks.

- **What only the page asks**: `pull` and `delete_model`. Another plugin's ask of one is refused (403), and so is an
  ask that names no asker; liminal-platform 0.34.0 refuses one over HTTP (401) unless its login shows that you are at
  the page. A platform that holds no login asks them as before. The 401 rests on the login's word that your browser is
  signed in, and a local login signs `secret` and `default` in with no password, so a program on this PC can sign
  itself in and ask them still: a proof that a program cannot make is the login's and the platform's to give, not this
  plugin's.
- **Before**, the platform handed an ask of any program on this PC (`POST /api/machines/vllm/ask` or `/job`, with a
  header anyone can send and a Host the client chooses, no sign-in) straight to the hook it named. `delete_model` with
  `[model]` deleted a downloaded model's files from this plugin's models folder, asked once. `pull` ran vLLM's hf to
  download a model after a `find` anyone asks, with your Hugging Face token where one is kept, its licence accepted
  by an argument the asker sets (`accept_licence`).
- **The base's changes** (an install, an instance added, a start, a stop, a key, a prompt sent) are liminal-libs
  1.99.0's to say, on `ModelServer`: this plugin names its own two alone, and the names add up along the class line.
  On an older library those are asked by anyone still.
- **As before**: `find` (a lookup at the Hub, with your token where one is kept) and `clear_found` (the lookups kept
  forgotten) are asked by anyone, as the base's reads are, and so are `serving` and `models_of`, which the harnesses
  ask through the platform. The library floor stays 1.62.0: a library before 1.66.0 does not read the word, and
  liminal-platform 0.34.0 reads it from the plugin itself.
- Tests: `tests/test_who_asks.py`, through the library's own App over the stand-in hf, Hub and disk: both refused to
  another plugin and to no one, hf not run and no file deleted; both asked from the page, the model deleted and the
  download run; the lookups and `serving` answered to a plugin. A hook taken out of `PAGE_ONLY_HOOKS` fails it.
  Skipped on a library before 1.66.0.

## 0.1.0 (2026-11-18)

The first release: vLLM as one of the platform's three inference plugins (the user, 2026-11-16: "claude i need 3
plugins for inference serving local models on the platform, :: lama.cpp, ollama and vLLM"; "they will be classified
as AI plugins"; "all three plugins need to allow installation and configuration of their respective code"; "also
remote connection to instances if possible"; "the plugins manage the services, the app can be started @ boot like a
service, ports can be configured via the plugin, the plugin should report conflicts"). A model server plugin on
liminal-libs 1.62.0's `ModelServer`, drawn under the AI heading in the Inference group (`order = 512`), its icon vLLM's
own mark.

- **Where it runs**: Linux on x86-64 with glibc 2.28 or newer, a WSL 2 distribution included, installs and runs vLLM;
  on Windows its instances are held by their address (one inside WSL is added as found at 127.0.0.1:8000). WSL 1,
  another processor and musl are said in words.
- **Install, update, uninstall** as confirmed jobs into the plugin's own folder, per user, without an administrator or
  sudo: uv 0.13.8 from its pinned archive (size and sha256), an environment on uv's own CPython 3.12.16, the vLLM
  0.33.0 wheel fetched and checked against its pinned size and sha256 and given to uv with PyTorch's CUDA 13.0 build
  (`--torch-backend=cu130`), then FlashInfer's kernels (`vllm download-kernels`, with the plugin's own uv first on
  PATH); refused in words without an NVIDIA card, with a driver older than 580, with less than 31 GB free (the
  install's peak: uv's cache and the environment side by side), or while a model is being downloaded. Its hosts, its
  parts, its licence and its estimated size (its makers publish no total) are said first; what is checked against a
  pinned sum is said, and what is not; the uninstall says first that the compile caches go with it. A vllm of the
  user's own is used as it is, never replaced (its hf found in its environment, through a pipx or `uv tool` link too).
- **Instances** run here, found or remote, through the base; a server per model, started offline, bound to 127.0.0.1
  unless shared (asked twice, with its key, the paths its key leaves open named: /invocations, /pause, /abort_requests
  and /update_weights among them), its statistics off (three switches and a do_not_track file), its caches in the
  plugin's folder, its key by environment alone; its settings: the model, the name it answers to, its GPU memory share
  (85% by default), its context length and its tool call parser. The harnesses are told the name a server answers to.
- **Models**: looked up at the Hub's API (licence, gate, files, exact size) before anything is downloaded; downloaded
  as a cancellable job with vLLM's own hf (its telemetry, update check and shared store off; the user's token only
  where one is kept, never on a command line), started in the models folder made first, cancelled too when the plugin
  is turned off; listed from the plugin's own models folder; deleted there; both refused with the folder on another
  system's drive; what fits a server's share of the card said. Serve it… opens Change… with the instance's own port,
  share and parser, the model filled in, and the name it answers to and its context left to follow the new model.
- **Main**: What leaves this machine, and On this system (Windows, this Linux, WSL, nvidia-smi, start at boot).
- **Its API**: eight cards (vLLM's server API, vllm the command, uv, hf, the Hugging Face Hub API, the package indexes,
  nvidia-smi, Start at sign-in), its pages read on 2026-11-18; and its Internal API words (`READ_HOOKS`, `KEEPS`).
- **The command line**: `python -m plugin_platform_vllm status | serving | models NAME | launch NAME`, reads only.

Tests (`tests/`): the contract, the cards, the install, the server, the models and the page, over stand-ins only; no
process, no socket, no download. Not yet confirmed by a real run: the README's list.

Needs liminal-libs>=1.62.0 (and liminal-platform 0.31.0 for the Inference group, Cancel and the stop of its servers
with the platform).
