"""What the vLLM plugin attaches to (plugin API 2.2; the user, 2026-11-11: "each plugin should reflect the the API its
attached to, and present links that provide documentation ... it should also expose more of what the API is about";
2026-11-16: "for all apps, and all plugins, there should be an external api tab"): vLLM's server API and its command,
uv, Hugging Face's hf command and its Hub's API, the package indexes the install reads, nvidia-smi and the systemd user
units a start at boot is. Each part is named with what the plugin does with it, each call it makes with what it makes
it for, and the notable calls it does not make. The addresses are vLLM 0.33.0's pages (/en/v0.33.0/, the pinned
release's) and the makers' own, read on 2026-11-18 (`VERIFIED`; the figures of 2026-11-16 read the release metadata);
liminal_libs.sources.apis.dead_links checks them with LIMINAL_VENDOR_PAGES=1."""
from __future__ import annotations

from liminal_libs.sources.apis import Api, Area, Call, Link

from . import release

VERIFIED = "2026-11-18"
SERVER = "vLLM's server API"
COMMAND = "vllm, the command"
UV = "uv"
HF = "hf, Hugging Face's command"
HUB = "Hugging Face Hub API"
INDEXES = "The package indexes"
NVIDIA = "nvidia-smi"
BOOT = "Start at sign-in"

DOC = "https://docs.vllm.ai/en/v0.33.0/"  # the pinned release's pages
HFDOC = "https://huggingface.co/docs/huggingface_hub/en/"
HUBDOC = "https://huggingface.co/docs/hub/"
UVDOC = "https://docs.astral.sh/uv/"
SYSTEMD = "https://www.freedesktop.org/software/systemd/man/latest/"
TASKS = "https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/"
VLLM_REPO = "https://github.com/vllm-project/vllm"

VLLM_SERVER = Api(
    name=SERVER, maker="the vLLM project", kind="rest",
    about=("The HTTP server `vllm serve` runs: OpenAI's API (models, chat and text completions, responses, "
           "embeddings), Anthropic's Messages, and vLLM's own health, version, tokenizer and metrics paths. One server "
           "serves one model, named when it starts: it has no call that downloads, deletes, loads or unloads one. The "
           "plugin asks an instance what it is and what it serves while its Models tab is shown, and sends one prompt "
           "on Try it…; the harnesses ask it through its OpenAI-compatible /v1."),
    base="http://127.0.0.1:8000 (an instance's own address: this machine's port, or another machine's address)",
    version="vLLM 0.33.0's OpenAI-compatible server",
    auth=("its key as a bearer where it was started with one (VLLM_API_KEY), asked only under /v1, /v2, /inference "
          "and /cohere: /invocations, /tokenize, /metrics, /pause, /abort_requests and /update_weights, among others, "
          "answer without it; none by default"),
    limits="one model a server, which holds its share of the GPU's memory from its start to its stop",
    costs="none: vLLM is free software (Apache-2.0)",
    links=(
        Link("OpenAI-Compatible Server", DOC + "serving/online_serving/openai_compatible_server/", "reference"),
        Link("Online Serving: its endpoints", DOC + "serving/online_serving/", "reference"),
        Link("Quickstart", DOC + "getting_started/quickstart/", "guide"),
        Link("Tool calling", DOC + "features/tool_calling/", "guide"),
        Link("Security (what its key does not guard)", DOC + "usage/security/", "auth"),
        Link("Production metrics", DOC + "usage/metrics/", "docs"),
        Link("vLLM 0.33.0's release notes", VLLM_REPO + "/releases/tag/v0.33.0rc3", "changelog"),
        Link("vllm-project/vllm", VLLM_REPO, "source"),
    ),
    areas=(
        Area("Models", "GET /v1/models: the one model it serves, its repository (root) and its context (max_model_len)",
             DOC + "serving/online_serving/", covered="its model, its context and its repository on the Models tab, "
                                                     "and in what the harnesses are told (serving)"),
        Area("Chat completions", "OpenAI's chat API, streamed or not, tools when a parser was named at its start",
             DOC + "serving/online_serving/openai_compatible_server/", covered="Try it…: one prompt, 512 tokens at "
                                                                             "most, not streamed"),
        Area("Health and version", "GET /health (503 once its engine has died), GET /version",
             DOC + "serving/online_serving/", covered="whether what answers is vLLM, its version, and whether its "
                                                     "engine runs"),
        Area("Completions", "OpenAI's text completions", DOC + "serving/online_serving/openai_compatible_server/"),
        Area("Responses", "OpenAI's Responses API", DOC + "serving/online_serving/openai_compatible_server/"),
        Area("Anthropic Messages", "Anthropic's Messages API and its token count, on the same port",
             DOC + "serving/online_serving/"),
        Area("Embeddings and pooling", "embeddings, scores, classification and reranking, for the models that pool",
             DOC + "serving/online_serving/"),
        Area("Tokenizer", "POST /tokenize and /detokenize, without its key", DOC + "serving/online_serving/"),
        Area("Metrics", "GET /metrics: Prometheus' text, without its key", DOC + "usage/metrics/"),
        Area("Invocations", "POST /invocations: the same inference as /v1, without its key", DOC + "usage/security/"),
        Area("Operational controls", "pause and resume, requests under way aborted and the model's weights replaced, "
                                     "without its key; sleep and wake only in its development mode, which opens "
                                     "unguarded endpoints", DOC + "usage/security/"),
        Area("Its API pages", "/docs and /redoc, FastAPI's own, which load scripts from the internet in a browser",
             DOC + "serving/online_serving/", covered="switched off at a start here (--disable-fastapi-docs)"),
    ),
    calls=(
        Call("GET /version", "its version: {\"version\": \"0.33.0\"}", "Health and version",
             used="whether what answers is vLLM, and which (the Models tab)", docs=DOC + "serving/online_serving/"),
        Call("GET /v1/models", "the model it serves, as an OpenAI list", "Models",
             used="its model, its repository and its context (the Models tab; models_of for the harnesses)",
             docs=DOC + "serving/online_serving/openai_compatible_server/"),
        Call("GET /health", "200 while its engine runs, 503 once it has died", "Health and version",
             used="whether its engine runs (the Models tab)", docs=DOC + "serving/online_serving/"),
        Call("POST /v1/chat/completions", "one chat answered", "Chat completions",
             used="Try it…: one prompt, 512 tokens and 4,000 characters at most, waited for 120 s",
             docs=DOC + "serving/online_serving/openai_compatible_server/"),
        Call("GET /metrics", "its counters and timings, for Prometheus", "Metrics", docs=DOC + "usage/metrics/"),
        Call("POST /tokenize", "a prompt's tokens", "Tokenizer", docs=DOC + "serving/online_serving/"),
        Call("POST /v1/completions", "a text completion", "Completions",
             docs=DOC + "serving/online_serving/openai_compatible_server/"),
        Call("POST /v1/responses", "a response, OpenAI's Responses way", "Responses",
             docs=DOC + "serving/online_serving/openai_compatible_server/"),
        Call("POST /v1/messages", "a message, Anthropic's way", "Anthropic Messages",
             docs=DOC + "serving/online_serving/"),
        Call("POST /v1/embeddings", "a text's embedding", "Embeddings and pooling",
             docs=DOC + "serving/online_serving/openai_compatible_server/"),
        Call("POST /invocations", "the same inference as /v1, unguarded by its key", "Invocations",
             docs=DOC + "usage/security/"),
        Call("POST /pause", "generation paused (answered 503) until /resume, without its key", "Operational controls",
             docs=DOC + "usage/security/", writes=True),
        Call("POST /abort_requests", "the requests under way ended, without its key", "Operational controls",
             docs=DOC + "usage/security/", writes=True),
        Call("POST /update_weights", "the model's weights replaced, without its key", "Operational controls",
             docs=DOC + "usage/security/", writes=True),
        Call("POST /sleep", "the weights moved to memory or dropped (development mode only)", "Operational controls",
             docs=DOC + "serving/online_serving/", writes=True),
        Call("GET /load", "requests on the GPU, counted with --enable-server-load-tracking", "Health and version",
             docs=DOC + "serving/online_serving/"),
    ),
    verified=VERIFIED)

VLLM_COMMAND = Api(
    name=COMMAND, maker="the vLLM project", kind="command",
    about=("The vllm command of vLLM's Python package: `vllm serve` runs the server for one model, `vllm "
           "download-kernels` installs FlashInfer's precompiled GPU kernels, and chat, complete, bench and "
           "collect-env are its clients and tools. It reports usage statistics (this machine's hardware and the "
           "server's settings) to stats.vllm.ai at its start and every 10 minutes unless told not to, and without "
           "FlashInfer's kernels it asks edge.urm.nvidia.com at its start; the plugin starts it with its statistics "
           "off and with the kernels installed."),
    base="vllm (home/app/0.33.0/venv/bin/vllm, this plugin's; or a vllm of yours on PATH, used as it is)",
    version="vLLM 0.33.0 (PyPI, 2026-11-02): Python 3.11 to 3.14, CUDA 13.0 wheels, NVIDIA's driver 580 or newer",
    auth="none of its own: the server's key is VLLM_API_KEY, given by environment (never --api-key)",
    limits="Linux only (its makers support no Windows build); one model a server",
    costs="none: free software (Apache-2.0)",
    links=(
        Link("Installation: GPU", DOC + "getting_started/installation/gpu/", "docs"),
        Link("The command line", DOC + "cli/", "reference"),
        Link("vllm serve", DOC + "cli/serve/", "reference"),
        Link("Server arguments and their YAML file", DOC + "configuration/serve_args/", "reference"),
        Link("Environment variables", DOC + "configuration/env_vars/", "reference"),
        Link("Usage stats collection (and opting out)", DOC + "usage/usage_stats/", "docs"),
        Link("Conserving memory", DOC + "configuration/conserving_memory/", "guide"),
        Link("Troubleshooting", DOC + "usage/troubleshooting/", "guide"),
        Link("Supported models", DOC + "models/supported_models/", "reference"),
        Link("vllm 0.33.0 on PyPI", "https://pypi.org/project/vllm/0.33.0/", "tool"),
        Link("vllm-project/vllm", VLLM_REPO, "source"),
    ),
    areas=(
        Area("serve", "a server for one model: its host, port, served name, GPU memory share, context, tool parser",
             DOC + "cli/serve/", covered=("a local instance's server: always a host (127.0.0.1, 0.0.0.0 only when "
                                          "shared), its port, its served name, its share, its context and parser, "
                                          "its API pages off, offline")),
        Area("download-kernels", "FlashInfer's precompiled kernels installed, so none is compiled at a start",
             DOC + "getting_started/installation/gpu/", covered="run once by the install, with this plugin's uv"),
        Area("Usage statistics", "what vLLM reports to stats.vllm.ai at its start and every 10 minutes",
             DOC + "usage/usage_stats/", covered=("off: VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, VLLM_DO_NOT_TRACK=1 and "
                                                  "a do_not_track file in its configuration folder")),
        Area("Environment variables", "VLLM_* and the Hub's own, read by the server", DOC + "configuration/env_vars/",
             covered=("VLLM_API_KEY, VLLM_CACHE_ROOT and VLLM_CONFIG_ROOT set; every other VLLM_* of the platform's "
                      "environment taken out")),
        Area("The YAML configuration", "vllm serve --config FILE: the arguments in a file",
             DOC + "configuration/serve_args/"),
        Area("Clients", "vllm chat and vllm complete, against a server's /v1", DOC + "cli/"),
        Area("Benchmarks and diagnostics", "vllm bench and vllm collect-env", DOC + "cli/"),
    ),
    calls=(
        Call("vllm serve", "MODEL --host H --port P --served-model-name N --gpu-memory-utilization S "
                           "[--max-model-len N] [--enable-auto-tool-choice --tool-call-parser X] "
                           "--disable-fastapi-docs",
             "serve", used="Start of a local instance, and its start at boot", docs=DOC + "cli/serve/", writes=True),
        Call("vllm download-kernels", "FlashInfer's kernels from its own wheel index", "download-kernels",
             used="the install's last step", docs=DOC + "getting_started/installation/gpu/", writes=True),
        Call("vllm --version", "the installed version (it imports every command first: slow)", "serve",
             docs=DOC + "cli/"),
        Call("vllm serve --config FILE", "a server's arguments from a YAML file", "The YAML configuration",
             docs=DOC + "configuration/serve_args/"),
        Call("vllm chat", "a chat against a server's /v1, in the terminal", "Clients", docs=DOC + "cli/"),
        Call("vllm complete", "a completion against a server's /v1", "Clients", docs=DOC + "cli/"),
        Call("vllm bench", "a server's or an engine's speed measured", "Benchmarks and diagnostics", docs=DOC + "cli/"),
        Call("vllm collect-env", "the whole environment printed, for a report", "Benchmarks and diagnostics",
             docs=DOC + "cli/"),
    ),
    verified=VERIFIED)

UV_TOOL = Api(
    name=UV, maker="Astral", kind="command",
    about=("uv, Astral's Python package and environment manager. The plugin brings its own pinned copy from its "
           "release archive (checked against its sha256) and runs it with everything it keeps inside the install's "
           "folder: a CPython 3.12.16 of its own, the environment vLLM is installed into, and its cache under the "
           "plugin's downloads/ while the install runs. No configuration file of yours or of a folder is read, and "
           "your own UV_* variables are taken out."),
    base=f"uv (home/app/0.33.0/uv/bin/uv, from {release.UV_FILE})",
    version=f"uv {release.UV} (2026-11-12): --torch-backend is a preview switch of it",
    auth="none: PyPI and PyTorch's index are read anonymously",
    limits="", costs="none: free software (MIT or Apache-2.0)",
    links=(
        Link("Installing uv", UVDOC + "getting-started/installation/", "docs"),
        Link("uv's command line", UVDOC + "reference/cli/", "reference"),
        Link("Environment variables", UVDOC + "reference/environment/", "reference"),
        Link("Where uv keeps things", UVDOC + "reference/storage/", "reference"),
        Link("Python versions", UVDOC + "concepts/python-versions/", "docs"),
        Link("Using uv with PyTorch", UVDOC + "guides/integration/pytorch/", "guide"),
        Link("The installer", UVDOC + "reference/installer/", "reference"),
        Link(f"uv {release.UV}", f"https://github.com/astral-sh/uv/releases/tag/{release.UV}", "changelog"),
        Link("astral-sh/uv", "https://github.com/astral-sh/uv", "source"),
    ),
    areas=(
        Area("Releases", "uv's own archives, one per system, each with its .sha256",
             UVDOC + "getting-started/installation/",
             covered=f"{release.UV_FILE}, pinned by its size and sha256"),
        Area("Environments", "uv venv: an environment on a Python asked for", UVDOC + "reference/cli/",
             covered="the environment vLLM runs from (--python 3.12 --managed-python --seed)"),
        Area("Packages", "uv pip install: packages into an environment, the PyTorch build chosen by --torch-backend",
             UVDOC + "guides/integration/pytorch/", covered="vLLM's wheel with PyTorch's CUDA 13.0 build (cu130)"),
        Area("Managed Python", "Pythons uv downloads (Astral's mirror first, GitHub after a failure) and checks",
             UVDOC + "concepts/python-versions/", covered="CPython 3.12.16, kept inside the install's folder"),
        Area("Tools", "uv tool: programs in environments of their own", UVDOC + "reference/cli/"),
        Area("Projects", "uv init, add, sync and run, over a project's pyproject.toml", UVDOC + "reference/cli/"),
        Area("Self update", "uv self update: refused for a copy its installer did not put there",
             UVDOC + "getting-started/installation/"),
    ),
    calls=(
        Call(f"GET {release.UV_FILE}", "uv's archive from its GitHub release", "Releases",
             used="the install's first download, checked against its pinned size and sha256",
             docs=UVDOC + "getting-started/installation/"),
        Call("uv venv", "--python 3.12 --managed-python --no-project --no-config --seed FOLDER", "Environments",
             used="the install's environment", docs=UVDOC + "reference/cli/", writes=True),
        Call("uv pip install", f"--python PYTHON --no-config {release.WHEEL} --torch-backend={release.TORCH}",
             "Packages", used="vLLM and what it needs into the environment", docs=UVDOC + "reference/cli/",
             writes=True),
        Call("uv python install", "a Python installed and registered (on Windows in its registry)", "Managed Python",
             docs=UVDOC + "concepts/python-versions/", writes=True),
        Call("uv tool install", "a tool in an environment of its own", "Tools", docs=UVDOC + "reference/cli/",
             writes=True),
        Call("uv self update", "uv updated in place", "Self update", docs=UVDOC + "getting-started/installation/",
             writes=True),
        Call("uv cache clean", "uv's cache emptied", "Packages", docs=UVDOC + "reference/cli/", writes=True),
    ),
    verified=VERIFIED)

HF_COMMAND = Api(
    name=HF, maker="Hugging Face", kind="command",
    about=("hf, the command of the huggingface_hub library that comes with vLLM's environment. The plugin downloads a "
           "model with it into its own models folder, told its folder (HF_HOME), its telemetry, its update check and "
           "its progress bars off, the Hub's shared store of files off, and the user's token only where one is kept. "
           "It still asks huggingface.co for its list of agent harnesses at most once a day (no switch but offline)."),
    base="hf (beside vllm in its environment's bin/)",
    version="huggingface_hub 1.31.0 or newer, as uv resolves vLLM's requirement",
    auth="the user's Hugging Face token as HF_TOKEN, where one is kept, for a gated or private model; never --token",
    limits="the Hub's rate limits (its Rate limits page)", costs="none for public models",
    links=(
        Link("Command Line Interface", HFDOC + "guides/cli", "guide"),
        Link("hf: its reference", HFDOC + "package_reference/cli", "reference"),
        Link("Understand caching", HFDOC + "guides/manage-cache", "docs"),
        Link("Environment variables", HFDOC + "package_reference/environment_variables", "reference"),
        Link("huggingface/huggingface_hub", "https://github.com/huggingface/huggingface_hub", "source"),
    ),
    areas=(
        Area("Downloads", "hf download: a repository's files into the cache", HFDOC + "guides/cli",
             covered="Download… of a model, quiet, into this plugin's models folder"),
        Area("The cache", "models--org--name folders of blobs, snapshots and refs", HFDOC + "guides/manage-cache",
             covered="read by this plugin to list what is downloaded, and deleted from it by Delete…"),
        Area("Environment variables", "HF_HOME, HF_TOKEN, HF_HUB_OFFLINE and the switches",
             HFDOC + "package_reference/environment_variables",
             covered=("HF_HOME, and HF_HUB_DISABLE_TELEMETRY, _UPDATE_CHECK, _SHARED_BLOBS and _PROGRESS_BARS set to "
                      "1; HF_HUB_OFFLINE=1 for a server")),
        Area("Cache tools", "hf cache ls, rm, prune and verify", HFDOC + "guides/manage-cache"),
        Area("Sign-in", "hf auth login: a token stored on the machine", HFDOC + "guides/cli"),
        Area("Repositories and uploads", "hf upload and hf repo: what an account publishes", HFDOC + "guides/cli"),
        Area("Lookups", "hf models info and hf download --dry-run: what the Hub says of a model",
             HFDOC + "package_reference/cli"),
    ),
    calls=(
        Call("hf download", "REPO --quiet: a model's files into HF_HOME's hub, the snapshot's path printed",
             "Downloads",
             used="Download… on the Models tab, as a job", docs=HFDOC + "guides/cli", writes=True),
        Call("hf download --dry-run", "what a download would take, rounded", "Lookups",
             docs=HFDOC + "package_reference/cli"),
        Call("hf models info", "a model's information as JSON (the library's field names)", "Lookups",
             docs=HFDOC + "package_reference/cli"),
        Call("hf cache ls", "the cache's repositories and their sizes", "Cache tools",
             docs=HFDOC + "guides/manage-cache"),
        Call("hf cache rm", "a repository deleted from the cache", "Cache tools", docs=HFDOC + "guides/manage-cache",
             writes=True),
        Call("hf cache prune", "unreferenced revisions, .incomplete files and unused shared files deleted",
             "Cache tools", docs=HFDOC + "guides/manage-cache", writes=True),
        Call("hf auth login", "a token stored on the machine (never from here)", "Sign-in", docs=HFDOC + "guides/cli",
             writes=True),
    ),
    verified=VERIFIED)

HUB_API = Api(
    name=HUB, maker="Hugging Face", kind="rest",
    about=("The Hugging Face Hub's own API: its models, datasets and spaces, their files and their cards. The plugin "
           "asks it, when a model is looked up, for the model's card data (its licence), its gate and its files, and "
           "for its exact size, before anything is downloaded. A download's files it sends on to the storage it "
           f"names per request ({' and '.join(release.HUB_STORAGE)} when this plugin was built), which hf reaches; "
           "the plugin itself asks huggingface.co alone."),
    base=release.HUB,
    version="the Hub's API as its OpenAPI specification gives it (2026-11-16); the model information path is the "
            "client library's",
    auth=("none for a public model; the user's token as a bearer, where one is kept (Settings), for a gated or "
          "private one"),
    limits=("per 5-minute window, by plan: 500 API requests for an address without an account, 1,000 for a free "
            "account (its Rate limits page); 429 past them"),
    costs="none to read public models; its own plans for accounts",
    links=(
        Link("Hub API Endpoints", HUBDOC + "api", "docs"),
        Link("OpenAPI Playground", "https://huggingface.co/spaces/huggingface/openapi", "reference"),
        Link("The Hub's OpenAPI specification", "https://huggingface.co/.well-known/openapi.json", "spec"),
        Link("HfApi: model_info", HFDOC + "package_reference/hf_api", "reference"),
        Link("Model cards", HUBDOC + "model-cards", "docs"),
        Link("Licenses", HUBDOC + "repositories-licenses", "reference"),
        Link("Gated models", HUBDOC + "models-gated", "guide"),
        Link("User access tokens", HUBDOC + "security-tokens", "auth"),
        Link("Rate limits", HUBDOC + "rate-limits", "limits"),
    ),
    areas=(
        Area("Model information", "GET /api/models/{repo}: its card's data, its gate, its files",
             HFDOC + "package_reference/hf_api", covered="a model's licence, whether it is gated, how many files"),
        Area("Folder sizes", "GET /api/models/{repo}/treesize/{rev}: the bytes of all files under a path",
             "https://huggingface.co/spaces/huggingface/openapi", covered="a model's exact size before a download"),
        Area("File listings", "GET .../tree/{rev} and POST .../paths-info/{rev}: files with their sizes",
             "https://huggingface.co/spaces/huggingface/openapi"),
        Area("Resolve", "GET /{repo}/resolve/{rev}/{file}: a file's content, sent on to its storage",
             HUBDOC + "rate-limits"),
        Area("Search", "GET /api/models: models by what they are", "https://huggingface.co/spaces/huggingface/openapi"),
        Area("Access requests", "a gated model's requests, granted by its authors", HUBDOC + "models-gated"),
        Area("Repositories", "repositories made, changed and deleted by their accounts",
             "https://huggingface.co/spaces/huggingface/openapi"),
    ),
    calls=(
        Call("GET /api/models/{repo}", "?expand=cardData&expand=gated&expand=siblings: its card, gate and files",
             "Model information", used="Look up: a model's licence, gate and files",
             docs=HFDOC + "package_reference/hf_api"),
        Call("GET /api/models/{repo}/treesize/main", "{\"path\": \"/\", \"size\": N}: the bytes of its files",
             "Folder sizes", used="Look up: a model's exact size",
             docs="https://huggingface.co/spaces/huggingface/openapi"),
        Call("GET /api/models/{repo}/tree/main", "its files with their sizes, a page at a time", "File listings",
             docs="https://huggingface.co/spaces/huggingface/openapi"),
        Call("POST /api/models/{repo}/paths-info/main", "named files' sizes", "File listings",
             docs="https://huggingface.co/spaces/huggingface/openapi"),
        Call("GET /{repo}/resolve/main/{file}", "a file's content (what hf downloads through)", "Resolve",
             docs=HUBDOC + "rate-limits"),
        Call("GET /api/models", "a search of the Hub's models", "Search",
             docs="https://huggingface.co/spaces/huggingface/openapi"),
    ),
    verified=VERIFIED)

PACKAGE_INDEXES = Api(
    name=INDEXES, maker="PyPI (the Python Software Foundation), PyTorch and FlashInfer", kind="feed",
    about=("The indexes vLLM's install is taken from: PyPI (vLLM's wheel, NVIDIA's CUDA 13 runtime and the packages "
           "vLLM pins), PyTorch's own cu130 index (torch, torchvision, torchaudio, torchcodec and triton, by uv's "
           "--torch-backend), FlashInfer's wheel index (its kernels, whose rows link to GitHub's release files) and "
           "Astral's mirror of the Python builds (uv's CPython; GitHub's releases after a failure). The plugin fetches "
           "the vLLM wheel itself, against its pinned size and sha256; the rest uv and FlashInfer's installer read."),
    base=("pypi.org, files.pythonhosted.org; download.pytorch.org/whl/cu130 (its files on download-r2.pytorch.org); "
          "flashinfer.ai/whl and flashinfer.ai/whl/cu130 (their files on github.com, sent on to "
          "release-assets.githubusercontent.com); releases.astral.sh"),
    version=f"vllm {release.VERSION}, torch 2.14.0+cu130, flashinfer 0.7.2.post1 (2026-11-16)",
    auth="none: read anonymously", limits="", costs="none",
    links=(
        Link("vllm 0.33.0 on PyPI", "https://pypi.org/project/vllm/0.33.0/", "tool"),
        Link("PyPI's JSON API", "https://docs.pypi.org/api/json/", "reference"),
        Link("PyTorch: Get Started", "https://pytorch.org/get-started/locally/", "guide"),
        Link("FlashInfer: Installation", "https://docs.flashinfer.ai/installation.html", "docs"),
        Link("FlashInfer: Command Line Interface", "https://docs.flashinfer.ai/cli.html", "reference"),
        Link("python-build-standalone", "https://github.com/astral-sh/python-build-standalone", "source"),
    ),
    areas=(
        Area("PyPI", "Python's package index and its file host", "https://docs.pypi.org/api/json/",
             covered="vLLM's wheel, checked against its pinned sum; what it needs, as PyPI gives it"),
        Area("PyTorch's cu130 index", "PyTorch's builds for CUDA 13.0", "https://pytorch.org/get-started/locally/",
             covered="torch, torchvision, torchaudio, torchcodec and triton, taken by uv"),
        Area("FlashInfer's index", "FlashInfer's kernels for each GPU family",
             "https://docs.flashinfer.ai/installation.html",
             covered="taken by `vllm download-kernels`, through this plugin's uv"),
        Area("Python builds", "the CPython builds uv downloads", "https://github.com/astral-sh/python-build-standalone",
             covered="CPython 3.12.16, checked by uv against the sum built into it"),
        Area("vLLM's nightly wheels", "wheels.vllm.ai/nightly: a wheel for each commit (pip is not supported there)",
             DOC + "getting_started/installation/gpu/"),
    ),
    calls=(
        Call(f"GET {release.WHEEL}", "vLLM 0.33.0's Linux x86-64 wheel from PyPI's file host", "PyPI",
             used="the install's second download, checked against its pinned size and sha256",
             docs="https://pypi.org/project/vllm/0.33.0/"),
        Call("GET /simple/{project}/", "an index's page of a project's files and their sums (what uv asks)", "PyPI",
             docs="https://docs.pypi.org/api/json/"),
    ),
    verified=VERIFIED)

NVIDIA_SMI = Api(
    name=NVIDIA, maker="NVIDIA", kind="command",
    about=("nvidia-smi, NVIDIA's System Management Interface, which comes with its driver. The plugin asks it for the "
           "cards' names, memory and driver, windowless, while the Models tab is shown and once inside an install "
           "(CUDA 13 needs driver 580 or newer), never for a status; under WSL it is Windows' driver's own, at "
           "/usr/lib/wsl/lib/nvidia-smi."),
    base="nvidia-smi (on PATH; under WSL /usr/lib/wsl/lib/nvidia-smi)",
    version="NVIDIA's driver's own (595.71 on this PC when the plan was read)",
    auth="none: what any user may read", limits="", costs="none",
    links=(
        Link("nvidia-smi", "https://docs.nvidia.com/deploy/nvidia-smi/index.html", "reference"),
        Link("CUDA on WSL", "https://docs.nvidia.com/cuda/wsl-user-guide/index.html", "guide"),
    ),
    areas=(
        Area("Queries", "--query-gpu: a card's properties as comma-separated values",
             "https://docs.nvidia.com/deploy/nvidia-smi/index.html",
             covered="index, name, memory (total, used, free) and driver of each card"),
        Area("Processes", "what runs on a card (not under WSL)",
             "https://docs.nvidia.com/deploy/nvidia-smi/index.html"),
        Area("Settings", "power limits, clocks and modes: changes, an administrator's",
             "https://docs.nvidia.com/deploy/nvidia-smi/index.html"),
    ),
    calls=(
        Call("nvidia-smi --query-gpu", "=index,name,memory.total,memory.used,memory.free,driver_version "
                                       "--format=csv,noheader,nounits", "Queries",
             used="the GPU table, what fits, and the install's driver check",
             docs="https://docs.nvidia.com/deploy/nvidia-smi/index.html"),
        Call("nvidia-smi --query-compute-apps", "the programs on each card", "Processes",
             docs="https://docs.nvidia.com/deploy/nvidia-smi/index.html"),
        Call("nvidia-smi -pl", "a card's power limit set", "Settings",
             docs="https://docs.nvidia.com/deploy/nvidia-smi/index.html", writes=True),
    ),
    verified=VERIFIED)

START_AT_SIGN_IN = Api(
    name=BOOT, maker="the systemd project (Microsoft's Task Scheduler on Windows)", kind="command",
    about=("A local instance started by the system when you sign in, a confirmed choice of its own: a systemd user "
           "unit liminal-ai-vllm-<instance>.service in ~/.config/systemd/user, enabled for default.target, started "
           "again 10 s after a failure and left failed after 5 starts in 600 s, running the platform's launcher, "
           "which reads the instance through your login at each start. No root is asked. On Windows the same choice "
           "is a scheduled task at your logon, which this plugin never makes: vLLM runs no server on Windows."),
    base="systemctl --user (your own user manager)",
    version="systemd's manual, latest; the unit written by liminal-libs 1.62.0's autostart",
    auth="your own user units: as you, no root",
    limits="systemd as the init (a WSL distribution runs it only when /etc/wsl.conf says so)", costs="",
    links=(
        Link("systemd's manual pages", SYSTEMD, "docs"),
        Link("systemctl(1)", SYSTEMD + "systemctl.html", "reference"),
        Link("systemd.unit(5)", SYSTEMD + "systemd.unit.html", "reference"),
        Link("systemd.service(5)", SYSTEMD + "systemd.service.html", "reference"),
        Link("systemd.special(7): the targets", SYSTEMD + "systemd.special.html", "reference"),
        Link("ScheduledTasks module", TASKS + "?view=windowsserver2025-ps", "reference"),
        Link("Task Scheduler", "https://learn.microsoft.com/en-us/windows/win32/taskschd/task-scheduler-start-page",
             "docs"),
    ),
    areas=(
        Area("User units", "a unit of your own, started with your user manager", SYSTEMD + "systemd.unit.html",
             covered="liminal-ai-vllm-<instance>.service, written, enabled, started, stopped and removed"),
        Area("Restarts", "Restart=, RestartSec=, StartLimitIntervalSec= and StartLimitBurst=",
             SYSTEMD + "systemd.service.html", covered="10 s after a failure; left failed after 5 starts in 600 s"),
        Area("Scheduled tasks (Windows)", "a task at your logon",
             TASKS + "register-scheduledtask?view=windowsserver2025-ps"),
    ),
    calls=(
        Call("systemctl --user daemon-reload", "the user manager reads its units again", "User units",
             used="after the unit is written or removed", docs=SYSTEMD + "systemctl.html"),
        Call("systemctl --user enable", "the unit wanted by default.target", "User units", used="At boot… on",
             docs=SYSTEMD + "systemctl.html", writes=True),
        Call("systemctl --user start", "the unit started now", "User units",
             used="Start of an instance that starts at boot", docs=SYSTEMD + "systemctl.html", writes=True),
        Call("systemctl --user stop", "the unit stopped now", "User units",
             used="Stop of an instance that starts at boot", docs=SYSTEMD + "systemctl.html", writes=True),
        Call("systemctl --user disable --now", "the unit stopped and no longer wanted", "User units",
             used="At boot… off, and Forget…", docs=SYSTEMD + "systemctl.html", writes=True),
        Call("systemctl --user reset-failed", "a failed unit's count forgotten", "Restarts",
             used="before a start, and when the unit is removed", docs=SYSTEMD + "systemctl.html", writes=True),
        Call("systemctl --user show", "-p LoadState,ActiveState,SubState,UnitFileState,Result,ExecStart", "User units",
             used="the At boot column, read at most every minute in a thread", docs=SYSTEMD + "systemctl.html"),
        Call("Register-ScheduledTask", "a task at your logon (Windows): never made by this plugin",
             "Scheduled tasks (Windows)", docs=TASKS + "register-scheduledtask?view=windowsserver2025-ps",
             writes=True),
    ),
    verified=VERIFIED)

APIS = (VLLM_SERVER, VLLM_COMMAND, UV_TOOL, HF_COMMAND, HUB_API, PACKAGE_INDEXES, NVIDIA_SMI, START_AT_SIGN_IN)
