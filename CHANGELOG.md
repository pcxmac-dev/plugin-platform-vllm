# Changelog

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
