# 🤖 Coder — AI Coding Agent

A powerful AI coding assistant that works with **any LLM** — local or cloud. Run `coder` from any directory and get an AI that can **write files, execute code, search the web, and install packages** autonomously.

**Works with Ollama (local), OpenRouter, Google Gemini, Groq, Together AI, Mistral, Hugging Face, OpenAI, and more.**

---

## ✨ Features

- **Multi-Provider** — Use local models (Ollama) or cloud APIs (OpenRouter, Gemini, Groq, etc.)
- **CLI Tool** — Install once, use `coder` from any directory, just like `claude` or `gh`
- **Interactive & One-shot Modes** — Chat interactively or pass a prompt directly
- **Agentic Loop** — AI calls tools, reads results, and keeps going until the job is done
- **Native Tool Calling** — Uses each provider's function-calling API for reliability
- **6 Built-in Tools** — Run code, read/write files, list directories, search the web, install packages
- **Streaming Output** — Responses stream token-by-token in real-time
- **Thinking Suppression** — Models with `<think>` blocks have reasoning hidden automatically
- **Premium CLI** — Rich-powered interface with colored panels, tables, and status indicators
- **Project Lifecycle** — 4-phase build system (MVP → Improve → Patch → Upgrade) with journal tracking
- **Debug Mode** — Inspect raw model output with `--debug`

---

## 🌐 Supported Providers

| Provider | Type | Tool Calling | API Key Required |
|----------|------|:------------:|:----------------:|
| **Ollama** | Local | ✅ | ❌ |
| **OpenRouter** | Cloud | ✅ | ✅ |
| **Google Gemini** | Cloud | ✅ | ✅ |
| **Groq** | Cloud | ✅ | ✅ |
| **Together AI** | Cloud | ✅ | ✅ |
| **Mistral** | Cloud | ✅ | ✅ |
| **Hugging Face** | Cloud | ✅ | ✅ |
| **OpenAI** | Cloud | ✅ | ✅ |

---

## 📋 Prerequisites

1. **Python 3.10+** — [Download](https://www.python.org/downloads/)
2. **For local models:** [Ollama](https://ollama.com/download) + a model (`ollama pull qwen3.5:9b`)
3. **For cloud providers:** An API key from your chosen service

---

## 🚀 Installation

```bash
# Clone the project
git clone https://github.com/TheNova6000/Coder.git
cd Coder

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install the package (with web search support)
pip install -e ".[all]"

# Verify it works
coder --version
# → coder 2.0.0
```

### Make it available globally

Add the venv Scripts folder to your system PATH so `coder` works from any terminal:

**Windows (PowerShell — one-time setup):**
```powershell
$venvPath = (Resolve-Path ".venv\Scripts").Path
$currentPath = [Environment]::GetEnvironmentVariable("Path", "User")
[Environment]::SetEnvironmentVariable("Path", "$currentPath;$venvPath", "User")
```

**macOS/Linux:**
```bash
echo 'export PATH="$(pwd)/.venv/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

Then **restart your terminal**. Now `coder` works from anywhere.

---

## ⚙️ Provider Setup

### Ollama (Local — Default)

No configuration needed. Just install Ollama and pull a model:

```bash
ollama pull qwen3.5:9b
coder
```

### Cloud Providers

Configure an API key using any of these methods:

**Method 1: CLI flag (one-off)**
```bash
coder -p openrouter --api-key sk-or-your-key-here "build a REST API"
```

**Method 2: Interactive config**
```
You ▸ /config openrouter sk-or-your-key-here
✓ API key saved for openrouter in ~/.coder/config.json
```

**Method 3: Environment variable**
```bash
export OPENROUTER_API_KEY=sk-or-your-key-here
export GEMINI_API_KEY=AIza...
export GROQ_API_KEY=gsk_...
export TOGETHER_API_KEY=...
export MISTRAL_API_KEY=...
export HF_API_KEY=hf_...
export OPENAI_API_KEY=sk-...
```

**Method 4: Config file** (`~/.coder/config.json`)
```json
{
  "default_provider": "openrouter",
  "default_model": "anthropic/claude-3.5-sonnet",
  "providers": {
    "openrouter": {"api_key": "sk-or-..."},
    "gemini": {"api_key": "AIza..."},
    "groq": {"api_key": "gsk_..."}
  }
}
```

---

## 🎮 Usage

### Interactive mode

```bash
coder                              # Uses default provider (Ollama)
coder -p openrouter                # Use OpenRouter
coder -p gemini                    # Use Google Gemini
coder -p groq                     # Use Groq
```

### One-shot mode

```bash
coder "fix the bug in app.py"
coder -p openrouter -m anthropic/claude-3.5-sonnet "write unit tests for utils.py"
coder -p gemini -m gemini-2.5-flash "create a Dockerfile for this project"
```

### Use a different model

```bash
coder -m qwen3.5:9b                          # Ollama model
coder -p openrouter -m meta-llama/llama-3.1-70b-instruct  # OpenRouter
coder -p groq -m llama-3.3-70b-versatile     # Groq
coder -p gemini -m gemini-2.5-pro            # Google Gemini
```

### All CLI options

```
usage: coder [-h] [--model MODEL] [--provider PROVIDER] [--api-key KEY]
             [--project PROJECT] [--debug] [--version] [prompt]

🤖 AI coding agent — local or cloud

positional arguments:
  prompt                Optional prompt for one-shot mode

options:
  -h, --help            show this help message and exit
  --model, -m MODEL     Model name (provider-specific)
  --provider, -p PROV   LLM provider (ollama, openrouter, gemini, groq, etc.)
  --api-key KEY         API key for cloud providers
  --project PROJECT     Open a project on startup
  --debug               Show raw model output for debugging
  --version, -v         show program's version number and exit
```

### Slash commands (inside interactive mode)

| Command | Action |
|---------|--------|
| `/provider [id]` | Switch provider or show current |
| `/providers` | List all providers and their status |
| `/config <id> <key>` | Save an API key |
| `/model [name]` | Switch model or show current |
| `/clear` | Reset conversation history |
| `/history` | Show conversation turns |
| `/new <name>` | Start a new project |
| `/open <name>` | Open an existing project |
| `/phase [1-4]` | Show/advance project phase |
| `/patch <desc>` | Apply a targeted change |
| `/upgrade` | Run Phase 4 upgrade |
| `/journal` | View project journal |
| `/projects` | List all projects |
| `/quit` | Exit |

---

## 🏗️ Project Structure

```
Coder/
├── pyproject.toml              # Package config — defines the `coder` CLI command
├── README.md
├── requirements.txt
├── LICENSE
│
├── codeagent/                  # Python package
│   ├── __init__.py             # Version & app name
│   ├── __main__.py             # python -m codeagent support
│   ├── cli.py                  # Main CLI — streaming, agentic loop, UI
│   ├── config.py               # Model params, system prompt
│   ├── tools.py                # 6 tool implementations + dispatcher
│   ├── project_manager.py      # 4-phase project lifecycle system
│   │
│   └── providers/              # LLM provider abstraction layer
│       ├── __init__.py         # Provider exports
│       ├── base.py             # BaseProvider abstract class
│       ├── ollama.py           # Ollama (local) provider
│       ├── openai_compat.py    # OpenAI-compatible (OpenRouter, Groq, etc.)
│       ├── gemini.py           # Google Gemini provider
│       └── config.py           # API key & provider config management
│
└── projects/                   # 🔒 Sandboxed workspace (auto-created)
```

---

## ⚙️ How It Works

```
  You type:  coder -p openrouter "write a fibonacci function and test it"
                │
                ▼
  ┌──────────────────────────┐
  │   Provider Layer         │ ◄── Abstracts Ollama / OpenAI / Gemini APIs
  │   (auto-selected)        │
  └──────────┬───────────────┘
             │
             │  Response includes:
             │  • Text (streamed to terminal)
             │  • tool_calls (provider-native)
             │
             ▼
  ┌──────────────────────────┐
  │   Tool Engine            │
  │                          │
  │  • run_code              │──▶ Executes Python/JS/Bash/PowerShell
  │  • write_file            │──▶ Creates/writes files
  │  • read_file             │──▶ Reads file contents
  │  • list_directory        │──▶ Lists directory entries
  │  • search_web            │──▶ DuckDuckGo search
  │  • install_package       │──▶ pip/npm/cargo install
  └──────────┬───────────────┘
             │
             │  Results fed back as
             │  role: "tool" messages
             │
             ▼
  ┌──────────────────────────┐
  │  Next turn               │──▶ Loops until no more tool calls
  │  (model sees results)    │    or MAX_TURNS (30) reached
  └──────────────────────────┘
```

---

## 🔒 Sandbox & Guardrails

| Guard | Description |
|-------|-------------|
| **Directory boundary** | All file operations confined to `projects/` directory |
| **Path traversal block** | `../../` and absolute escape paths are rejected |
| **Source protection** | The `codeagent/` package directory cannot be modified |
| **Extension block** | Dangerous file types (`.exe`, `.bat`, `.ps1`, etc.) cannot be created |
| **Config protection** | Protected files (`pyproject.toml`, `.env`, etc.) cannot be overwritten |
| **Size limit** | Single file writes capped at 10 MB |
| **Execution timeout** | Code execution times out after 30 seconds |

---

## 🔧 Configuration

### Model parameters

Edit `codeagent/config.py`:

```python
TEMPERATURE   = 0.2        # 0.0 = deterministic, 1.0 = creative
MAX_CONTEXT   = 65536      # Context window (tokens)
MAX_PREDICT   = 16384      # Max output tokens per turn
MAX_TURNS     = 30         # Max agentic loop iterations
```

### Provider defaults

Edit `~/.coder/config.json`:

```json
{
  "default_provider": "ollama",
  "default_model": "qwen3.5:9b"
}
```

---

## 🤔 Recommended Models

### Local (Ollama)

| Model | Size | RAM | Best For |
|-------|------|-----|----------|
| `qwen3.5:9b` | 9B | ~8 GB | Great reasoning + tool calling |
| `qwen2.5-coder:7b` | 7B | ~6 GB | Fast, excellent code quality |
| `qwen2.5-coder:32b` | 32B | ~24 GB | Near-GPT4 code quality |

### Cloud

| Provider | Model | Best For |
|----------|-------|----------|
| OpenRouter | `anthropic/claude-3.5-sonnet` | Top-tier coding |
| OpenRouter | `meta-llama/llama-3.1-70b-instruct` | Free tier available |
| Gemini | `gemini-2.5-flash` | Fast, free tier |
| Gemini | `gemini-2.5-pro` | Best quality |
| Groq | `llama-3.3-70b-versatile` | Fastest inference |

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| `coder` not found | Add `.venv\Scripts` to PATH or use `.venv\Scripts\coder.exe` |
| Cannot connect to Ollama | Run `ollama serve` (if error = already running) |
| Model not found | `ollama pull MODEL_NAME` or check provider's model list |
| Invalid API key | Check key with `/providers` or reconfigure with `/config` |
| Slow responses | Reduce `MAX_CONTEXT` or use a smaller/faster model |
| Model not calling tools | Use `qwen3.5:9b` (Ollama) or `claude-3.5-sonnet` (cloud) |

---

## 📄 License

MIT — do whatever you want with it.
