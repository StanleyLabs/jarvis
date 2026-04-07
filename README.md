# Local LLM Assistant

A modular local LLM assistant designed to run on macOS (development) and NVIDIA Jetson Orin Nano Super (deployment).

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
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Mac, this automatically installs `mlx-whisper` for GPU-accelerated STT. On Jetson/Linux, it's skipped (not compatible).

### 4. Configure

Edit `config.yaml` to set your model, system prompt, and enable/disable modules.

Persistent memory is configured in the `memory` section. Jarvis reads these files every turn:

- `memory/SOUL.md` — identity, personality, purpose
- `memory/USER.md` — durable user facts/preferences
- `memory/MEMORY.md` — long-term project/context notes

With `memory.auto_update: true`, Jarvis automatically appends important facts from each conversation turn.
Routing is explicit: Jarvis-self updates go to `memory/SOUL.md`, user-related updates go to `memory/USER.md`, and important conversation/project memory goes to `memory/MEMORY.md`.
When auto-appending, each stored note is written as a self-contained explanatory memory (not a shorthand fragment) so it remains clear in future sessions.

Runtime awareness is stored in `memory/RUNTIME.md`:
- Tracks first activation, activation count, last active/shutdown times
- Injects uptime and inactivity-gap context into each chat turn
- Helps Jarvis acknowledge first boot or long inactive periods naturally while staying explicit that it is AI

Agent mode is enabled by default:
- Jarvis now runs a short loop each turn: decide if tools are needed, call tool(s), then produce final answer
- Built-in tools include `web_search`, `math_eval`, and `get_time`
- Configure behavior in `config.yaml` under the `agent` section (`enabled`, `max_steps`, tool toggles)

Perception guardrails are injected every turn:
- Jarvis is explicitly told which capabilities are on/off (camera, voice, text)
- Jarvis must not claim visual perception unless a live `Camera observation:` context line exists
- If camera is off or no live observation is available, Jarvis should say vision is unavailable instead of guessing

### 5. Run

```bash
python main.py
```

Or run the text CLI directly:

```bash
python -m interfaces.text_cli
```

## GPU Acceleration

STT (speech-to-text) auto-detects the best backend per platform:

| Platform | STT Backend | GPU | Notes |
|----------|-------------|-----|-------|
| macOS (Apple Silicon) | mlx-whisper | Metal (automatic) | ~7x faster than CPU. Installed via `pip`. |
| Jetson (aarch64) | faster-whisper | CUDA (opt-in) | PyPI wheels are CPU-only. See below for GPU. |

### Jetson GPU Setup

The `faster-whisper` pip package uses CTranslate2, whose aarch64 PyPI wheels are CPU-only. For GPU on Jetson:

1. **Build CTranslate2 from source** with CUDA enabled — see the [Jetson build docs](https://github.com/OpenNMT/CTranslate2/pull/2019).

2. Then set in `config.yaml`:

```yaml
voice:
  stt_device: 'cuda'
  stt_compute_type: 'float16'
```

CPU mode works out of the box and is fine for `tiny.en` / `base.en` models.

## Jetson Setup

The Jetson requires a few extra system packages and configuration.

### System dependencies

```bash
sudo apt install libportaudio2 portaudio19-dev espeak-ng
```

### Audio hardware

The Jetson has no built-in mic or speakers — you'll need a USB microphone and USB speaker/headphones (or an audio HAT).

To find your device indices:

```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
```

Then set them in `config.yaml`:

```yaml
voice:
  audio_input_device: 1   # your USB mic index
  audio_output_device: 2  # your USB speaker index
```

## Project Structure

```
├── config.yaml            # Feature toggles + settings
├── main.py                # Entry point / orchestrator
├── requirements.txt
├── core/
│   ├── agent.py           # Agent loop executor (tool-use + final answer)
│   ├── brain.py           # LLM interface (Ollama wrapper)
│   ├── tools.py           # Built-in tools (web search, math, time)
│   └── conversation.py    # Chat history + context management
├── interfaces/
│   ├── text_cli.py        # Phase 1: terminal REPL
│   ├── tts.py             # TTS backends (Kokoro, macOS say, espeak)
│   └── voice.py           # Phase 2: STT + wake word + voice loop
└── perception/
    └── camera.py           # Phase 3: vision pipeline (placeholder)
```
