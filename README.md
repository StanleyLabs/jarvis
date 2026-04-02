# Local LLM Assistant

A modular, extensible local LLM assistant designed to run on macOS (development) and NVIDIA Jetson Orin Nano Super (deployment).

## Phases

- **Phase 1** — Text-based chat (CLI) ✅
- **Phase 2** — Voice input (STT) + voice output (TTS) ✅
- **Phase 3** — Camera perception + vision 🔜

## Setup

### 1. Install Ollama

**macOS:**

```bash
brew install ollama
```

**Jetson (ARM64 Linux):**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Pull a model

```bash
ollama pull llama3.2:3b
```

For the Jetson with 8GB RAM, `llama3.2:3b` or `phi3:mini` are good starting points.

### 3. Install Python dependencies

```bash
cd local-llm
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Configure

Edit `config.yaml` to set your model, system prompt, and enable/disable modules.

### 5. Run

```bash
python main.py
```

Or run directly:

```bash
python -m interfaces.text_cli
```

## Project Structure

```
local-llm/
├── config.yaml            # Feature toggles + settings
├── main.py                # Entry point / orchestrator
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── brain.py           # LLM interface (ollama wrapper)
│   └── conversation.py    # Chat history + context management
├── interfaces/
│   ├── __init__.py
│   ├── text_cli.py        # Phase 1: terminal REPL
│   └── voice.py           # Phase 2: STT + TTS (placeholder)
└── perception/
    ├── __init__.py
    └── camera.py           # Phase 3: vision pipeline (placeholder)
```
