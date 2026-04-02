from __future__ import annotations

"""
Voice interface — Phase 2.

STT: faster-whisper (offline, CPU or GPU)
TTS: Kokoro (82M param neural TTS via ONNX — high quality, fully offline)
     Falls back to macOS `say` or espeak if Kokoro models aren't downloaded.

Audio capture: sounddevice with energy-based silence detection.

Setup:
  pip install kokoro-onnx faster-whisper sounddevice numpy
  python -c "from interfaces.voice import KokoroTTS; KokoroTTS.download_models()"
"""

import asyncio
import logging
import os
import platform
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from num2words import num2words

from core.brain import Brain

# Suppress noisy phonemizer warnings from Kokoro's TTS pipeline
logging.getLogger("phonemizer").setLevel(logging.ERROR)
from core.conversation import Conversation


# ─── Text Normalization for TTS ──────────────────────────────────

def normalize_text_for_speech(text: str) -> str:
	"""
	Convert numbers, symbols, and abbreviations into speakable text.

	Handles:
	  - Comma-separated numbers: 100,000 → one hundred thousand
	  - Decimals: 1.3 → one point three
	  - Currency: $5.99 → five dollars and ninety-nine cents
	  - Percentages: 50% → fifty percent
	  - Ordinals: 1st, 2nd, 3rd → first, second, third
	  - Negative numbers: -5 → negative five
	  - Fractions written as X/Y: 3/4 → three quarters
	"""

	# Currency: $X.XX or $X,XXX
	def replace_currency(m):
		symbol = m.group(1)
		amount = m.group(2).replace(",", "")
		currency_names = {"$": "dollar", "£": "pound", "€": "euro"}
		name = currency_names.get(symbol, symbol)
		try:
			val = float(amount)
			if val == int(val):
				words = num2words(int(val))
				unit = name + ("s" if int(val) != 1 else "")
				return f"{words} {unit}"
			else:
				dollars = int(val)
				cents = round((val - dollars) * 100)
				d_word = num2words(dollars) if dollars else "zero"
				c_word = num2words(cents)
				d_unit = name + ("s" if dollars != 1 else "")
				c_unit = "cent" + ("s" if cents != 1 else "")
				return f"{d_word} {d_unit} and {c_word} {c_unit}"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'([$£€])([\d,]+\.?\d*)', replace_currency, text)

	# Percentages: 50% → fifty percent
	def replace_percent(m):
		num_str = m.group(1).replace(",", "")
		try:
			val = float(num_str)
			if val == int(val):
				return f"{num2words(int(val))} percent"
			return f"{num2words(val)} percent"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'([\d,]+\.?\d*)%', replace_percent, text)

	# Ordinals: 1st, 2nd, 3rd, 4th, 21st, etc.
	def replace_ordinal(m):
		num = int(m.group(1))
		try:
			return num2words(num, to="ordinal")
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'(\d+)(?:st|nd|rd|th)\b', replace_ordinal, text)

	# Negative numbers: -5 → negative five
	def replace_negative(m):
		num_str = m.group(1).replace(",", "")
		try:
			val = float(num_str)
			if val == int(val):
				return f"negative {num2words(int(val))}"
			return f"negative {num2words(val)}"
		except (ValueError, OverflowError):
			return m.group(0)

	text = re.sub(r'-(\d[\d,]*\.?\d*)', replace_negative, text)

	# General numbers with commas and/or decimals: 100,000 or 1.3 or 1,000.5
	def replace_number(m):
		num_str = m.group(0).replace(",", "")
		try:
			if "." in num_str:
				return num2words(float(num_str))
			else:
				return num2words(int(num_str))
		except (ValueError, OverflowError):
			return m.group(0)

	# Match numbers with commas (1,000+) or decimal numbers, but not bare integers
	# that are part of other tokens (like dates already handled)
	text = re.sub(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?', replace_number, text)  # comma-separated
	text = re.sub(r'\b\d+\.\d+\b', replace_number, text)                  # decimals like 1.3
	# Plain integers (standalone) — skip single digits to avoid over-converting
	text = re.sub(r'\b(\d{2,})\b', lambda m: replace_number(m) if not re.search(r'[/$£€%]', text[max(0,m.start()-1):m.start()]) else m.group(0), text)

	return text


# ─── Model file paths ───────────────────────────────────────────

# Store Kokoro model files in a `models/` dir relative to project root
MODELS_DIR = Path(__file__).parent.parent / "models"
KOKORO_ONNX_PATH = MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES_PATH = MODELS_DIR / "voices-v1.0.bin"

KOKORO_ONNX_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


# ─── TTS Backends ────────────────────────────────────────────────

class BaseTTS:
	"""Base class for text-to-speech backends."""
	def speak(self, text: str):
		raise NotImplementedError


class KokoroTTS(BaseTTS):
	"""
	High-quality neural TTS using Kokoro-82M via ONNX runtime.

	Runs on CPU (all platforms) with near real-time performance.
	Supports 54+ voices across 8 languages.

	Voice naming convention:
	  af_ = American Female   am_ = American Male
	  bf_ = British Female    bm_ = British Male

	Good voices: af_heart, af_bella, af_nicole, af_sarah,
	             am_adam, am_michael, bf_emma, bm_george
	"""

	def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
		from kokoro_onnx import Kokoro

		if not KOKORO_ONNX_PATH.exists() or not KOKORO_VOICES_PATH.exists():
			print("[voice] Kokoro model files not found. Downloading...")
			self.download_models()

		self.voice = voice
		self.speed = speed
		self.lang = lang
		self.kokoro = Kokoro(str(KOKORO_ONNX_PATH), str(KOKORO_VOICES_PATH))
		print(f"[voice] Kokoro TTS ready (voice={voice}, speed={speed})")

	def speak(self, text: str):
		"""Generate speech and play it. Uses streaming for longer text."""
		if not text.strip():
			return

		# Normalize numbers, currency, etc. into speakable words
		text = normalize_text_for_speech(text)

		# Use async streaming for natural playback on longer responses
		# Each chunk starts playing as soon as it's synthesized
		asyncio.run(self._speak_stream(text))

	async def _speak_stream(self, text: str):
		"""Stream audio chunks — starts playing before full synthesis is done."""
		stream = self.kokoro.create_stream(
			text,
			voice=self.voice,
			speed=self.speed,
			lang=self.lang,
		)
		async for samples, sample_rate in stream:
			sd.play(samples, sample_rate)
			sd.wait()

	def speak_sync(self, text: str):
		"""Non-streaming fallback — synthesize all at once, then play."""
		if not text.strip():
			return
		text = normalize_text_for_speech(text)
		samples, sample_rate = self.kokoro.create(
			text,
			voice=self.voice,
			speed=self.speed,
			lang=self.lang,
		)
		sd.play(samples, sample_rate)
		sd.wait()

	@staticmethod
	def download_models():
		"""Download Kokoro ONNX model and voice files."""
		MODELS_DIR.mkdir(parents=True, exist_ok=True)

		for url, path in [
			(KOKORO_ONNX_URL, KOKORO_ONNX_PATH),
			(KOKORO_VOICES_URL, KOKORO_VOICES_PATH),
		]:
			if path.exists():
				print(f"[voice] Already exists: {path.name}")
				continue
			print(f"[voice] Downloading {path.name}...")
			urllib.request.urlretrieve(url, str(path))
			size_mb = path.stat().st_size / (1024 * 1024)
			print(f"[voice] Downloaded {path.name} ({size_mb:.1f} MB)")

	@staticmethod
	def list_voices():
		"""Print available voice options."""
		voices = {
			"American Female": [
				"af_alloy", "af_aoede", "af_bella", "af_heart",
				"af_jessica", "af_kore", "af_nicole", "af_nova",
				"af_river", "af_sarah", "af_sky",
			],
			"American Male": ["am_adam", "am_echo", "am_eric", "am_liam", "am_michael", "am_onyx"],
			"British Female": ["bf_emma", "bf_isabella"],
			"British Male": ["bm_george", "bm_lewis"],
		}
		for category, names in voices.items():
			print(f"\n  {category}:")
			for name in names:
				print(f"    {name}")


class MacOSTTS(BaseTTS):
	"""Fallback: uses macOS built-in `say` command."""
	def __init__(self, voice: str = "Samantha", rate: int = 190):
		self.voice = voice
		self.rate = rate

	def speak(self, text: str):
		subprocess.run(
			["say", "-v", self.voice, "-r", str(self.rate), text],
			check=True,
		)


class EspeakTTS(BaseTTS):
	"""Fallback: espeak. Low quality but widely available on Linux."""
	def speak(self, text: str):
		subprocess.run(["espeak", text], check=True, capture_output=True)


def get_tts_backend(config: dict) -> BaseTTS:
	"""
	Initialize the best available TTS backend.

	Priority: Kokoro → macOS say → espeak
	Set tts_backend in config to force a specific one.
	"""
	backend_name = config.get("tts_backend", "kokoro")

	# Try Kokoro first (best quality, cross-platform)
	if backend_name == "kokoro":
		try:
			voice = config.get("kokoro_voice", "af_heart")
			speed = config.get("kokoro_speed", 1.0)
			lang = config.get("kokoro_lang", "en-us")
			return KokoroTTS(voice=voice, speed=speed, lang=lang)
		except Exception as e:
			print(f"[voice] Kokoro init failed: {e}")
			print("[voice] Falling back to system TTS...")

	# Platform fallbacks
	system = platform.system()
	if system == "Darwin":
		voice = config.get("macos_voice", "Samantha")
		rate = config.get("macos_rate", 190)
		print(f"[voice] TTS backend: macOS say (voice={voice})")
		return MacOSTTS(voice=voice, rate=rate)
	else:
		print("[voice] TTS backend: espeak (fallback)")
		return EspeakTTS()


# ─── Microphone Recorder ────────────────────────────────────────

class MicRecorder:
	"""
	Records audio from the microphone with energy-based silence detection.

	Flow:
	  1. (Optional) Calibrate to room noise level
	  2. Start recording
	  3. Wait for speech (energy above threshold)
	  4. Keep recording until sustained silence
	  5. Return the recorded audio as a numpy array

	Features:
	  - auto_calibrate: measures ambient noise and sets threshold automatically
	  - min_duration: won't stop recording before this time, even if silent
	  - pause_timeout: how long a mid-speech pause is tolerated before stopping
	"""

	def __init__(
		self,
		sample_rate: int = 16000,
		channels: int = 1,
		silence_threshold: float = 0.005,
		silence_timeout: float = 2.0,
		pause_timeout: float = 1.5,
		min_duration: float = 1.0,
		max_duration: float = 30.0,
		chunk_duration: float = 0.1,
	):
		self.sample_rate = sample_rate
		self.channels = channels
		self.silence_threshold = silence_threshold
		self.silence_timeout = silence_timeout
		self.pause_timeout = pause_timeout
		self.min_duration = min_duration
		self.max_duration = max_duration
		self.chunk_size = int(sample_rate * chunk_duration)

	def calibrate(self, duration: float = 2.0, multiplier: float = 2.5):
		"""
		Listen to ambient room noise and set silence_threshold automatically.

		Records `duration` seconds of silence, measures the average energy,
		and sets the threshold to `multiplier` times the noise floor.
		This way speech only needs to be louder than background noise,
		not louder than some arbitrary hardcoded value.
		"""
		print(f"[mic] Calibrating... (be quiet for {duration:.0f}s)", end="", flush=True)

		num_chunks = int(duration * self.sample_rate / self.chunk_size)
		energies = []

		with sd.InputStream(
			samplerate=self.sample_rate,
			channels=self.channels,
			dtype="float32",
			blocksize=self.chunk_size,
		) as stream:
			for _ in range(num_chunks):
				audio_chunk, _ = stream.read(self.chunk_size)
				energy = np.sqrt(np.mean(audio_chunk ** 2))
				energies.append(energy)

		noise_floor = np.mean(energies)
		noise_peak = np.max(energies)
		old_threshold = self.silence_threshold
		# Set threshold above the peak noise, not just the average,
		# to avoid triggering on random noise spikes
		self.silence_threshold = max(
			noise_peak * multiplier,
			0.002,  # absolute minimum so it doesn't go to zero
		)

		print(f"\r\033[K[mic] Calibrated: noise floor={noise_floor:.5f}, "
			  f"peak={noise_peak:.5f}, threshold={self.silence_threshold:.5f} "
			  f"(was {old_threshold:.5f})")

		return self.silence_threshold

	def record(self) -> np.ndarray:
		"""
		Record from the mic until the user stops speaking.
		Opens and closes its own stream. Use record_from_stream()
		for persistent stream scenarios.
		Returns numpy float32 array at self.sample_rate.
		"""
		with sd.InputStream(
			samplerate=self.sample_rate,
			channels=self.channels,
			dtype="float32",
			blocksize=self.chunk_size,
		) as stream:
			return self.record_from_stream(stream)

	def record_from_stream(self, stream) -> np.ndarray:
		"""
		Record from an already-open InputStream until speech ends.
		Keeps the stream open — caller manages its lifecycle.
		Returns numpy float32 array at self.sample_rate.
		"""
		chunks = []
		silent_chunks = 0
		speech_started = False
		max_chunks = int(self.max_duration * self.sample_rate / self.chunk_size)
		silence_limit = int(self.silence_timeout * self.sample_rate / self.chunk_size)
		pause_limit = int(self.pause_timeout * self.sample_rate / self.chunk_size)
		min_chunks = int(self.min_duration * self.sample_rate / self.chunk_size)
		recorded_chunks = 0

		for _ in range(max_chunks):
			audio_chunk, _overflowed = stream.read(self.chunk_size)
			energy = np.sqrt(np.mean(audio_chunk ** 2))

			if energy > self.silence_threshold:
				if not speech_started:
					speech_started = True
				silent_chunks = 0
				chunks.append(audio_chunk.copy())
				recorded_chunks += 1
			elif speech_started:
				silent_chunks += 1
				chunks.append(audio_chunk.copy())
				recorded_chunks += 1
				if recorded_chunks < min_chunks:
					continue
				if silent_chunks >= pause_limit:
					break
			else:
				silent_chunks += 1
				if silent_chunks >= silence_limit:
					break

		if not chunks:
			return np.array([], dtype=np.float32)

		return np.concatenate(chunks, axis=0).flatten()


# ─── Wake Word Detector ─────────────────────────────────────────

class WakeWordDetector:
	"""
	Detects a wake word using openwakeword on a continuous audio stream,
	then captures the command audio that follows.

	This runs on a SINGLE continuous mic stream, so there's zero gap
	between wake word detection and command capture. Handles both:
	  - "Hey Jarvis, what time is it?" → returns command audio
	  - "Hey Jarvis" (pause) → returns empty array (two-step mode)

	Timing parameters:
	  grace_period:       seconds after wake word before silence can trigger two-step mode
	  pause_timeout:      how long a mid-speech pause is allowed
	  silence_timeout:    how long to wait for speech to start before giving up (two-step)
	  min_command_duration: minimum recording time once speech starts
	"""

	def __init__(
		self,
		model_name: str = "hey_jarvis",
		threshold: float = 0.5,
		sample_rate: int = 16000,
		silence_threshold: float = 0.01,
		silence_timeout: float = 2.0,
		pause_timeout: float = 1.5,
		grace_period: float = 1.0,
		min_command_duration: float = 0.5,
		max_duration: float = 30.0,
	):
		from openwakeword.model import Model as OWWModel
		import openwakeword

		# Download the model if not already present
		openwakeword.utils.download_models([model_name])

		self.oww = OWWModel(wakeword_models=[model_name])
		# Get the actual key name used in predictions
		self.model_key = list(self.oww.models.keys())[0]
		self.threshold = threshold
		self.sample_rate = sample_rate
		self.silence_threshold = silence_threshold
		self.silence_timeout = silence_timeout
		self.pause_timeout = pause_timeout
		self.grace_period = grace_period
		self.min_command_duration = min_command_duration
		self.max_duration = max_duration
		# openwakeword expects 1280-sample chunks at 16kHz (~80ms)
		self.chunk_size = 1280

		print(f"[wake] Loaded model: {self.model_key} (threshold={threshold})")

	def wait_for_wake_word_and_capture(self) -> np.ndarray | None:
		"""
		Block until wake word is detected, then record until silence.

		Uses a pre-buffer to capture command audio that may overlap
		with the wake word detection window (since openwakeword takes
		a few frames to build confidence and fire).

		Returns:
		  - numpy audio array of the command (post-wake-word speech)
		  - empty array if only the wake word was spoken (two-step mode)
		  - None if max duration exceeded without wake word
		"""
		from collections import deque

		command_chunks = []
		saved_pre_buffer = []
		wake_detected = False
		silent_chunks = 0
		speech_after_wake = False
		chunks_since_wake = 0

		max_chunks = int(self.max_duration * self.sample_rate / self.chunk_size)
		# Grace period: don't trigger two-step until this many chunks after wake
		grace_chunks = int(self.grace_period * self.sample_rate / self.chunk_size)
		# How long to wait for speech to start (after grace period)
		silence_limit = int(self.silence_timeout * self.sample_rate / self.chunk_size)
		# How long a mid-speech pause is tolerated
		pause_limit = int(self.pause_timeout * self.sample_rate / self.chunk_size)
		# Minimum recording once speech starts
		min_cmd_chunks = int(self.min_command_duration * self.sample_rate / self.chunk_size)
		speech_chunks = 0

		# Pre-buffer: keep the last ~0.5s of audio so we capture
		# command speech that started before detection fired.
		pre_buffer_size = 6  # ~480ms at 80ms/chunk
		pre_buffer = deque(maxlen=pre_buffer_size)

		with sd.InputStream(
			samplerate=self.sample_rate,
			channels=1,
			dtype="int16",
			blocksize=self.chunk_size,
		) as stream:
			for _ in range(max_chunks):
				audio_chunk, _ = stream.read(self.chunk_size)
				audio_flat = audio_chunk.flatten()
				audio_f32 = audio_flat.astype(np.float32) / 32767.0

				if not wake_detected:
					# Store float32 version in pre-buffer
					pre_buffer.append(audio_f32.copy())

					# Feed raw int16 audio to openwakeword
					prediction = self.oww.predict(audio_flat)

					if prediction[self.model_key] > self.threshold:
						wake_detected = True
						self.oww.reset()

						# Save the pre-buffer but DON'T add it to command_chunks yet.
						# We only prepend it if actual speech follows (single utterance).
						# If silence follows (two-step), we discard it.
						saved_pre_buffer = list(pre_buffer)
						pre_buffer.clear()

						# Fall through to process this chunk as potential command audio

				if wake_detected:
					chunks_since_wake += 1
					energy = np.sqrt(np.mean(audio_f32 ** 2))

					if energy > self.silence_threshold:
						if not speech_after_wake:
							speech_after_wake = True
							# First speech after wake — prepend the pre-buffer
							command_chunks.extend(saved_pre_buffer)
							saved_pre_buffer = []
						silent_chunks = 0
						speech_chunks += 1
						command_chunks.append(audio_f32.copy())
					elif speech_after_wake:
						# Mid-speech pause
						silent_chunks += 1
						command_chunks.append(audio_f32.copy())
						# Don't cut off before minimum command duration
						if speech_chunks >= min_cmd_chunks and silent_chunks >= pause_limit:
							break
					else:
						# Still waiting for speech after wake word
						silent_chunks += 1
						# During grace period, don't give up — user may still be speaking
						if chunks_since_wake <= grace_chunks:
							continue
						if silent_chunks >= silence_limit:
							# No speech came — two-step mode
							break

		if not wake_detected:
			return None

		if not speech_after_wake:
			return np.array([], dtype=np.float32)

		# Trim leading silence from command audio so whisper
		# gets a clean signal starting near actual speech
		audio = np.concatenate(command_chunks, axis=0).flatten()
		frame_size = self.chunk_size
		for i in range(0, len(audio) - frame_size, frame_size):
			frame = audio[i:i + frame_size]
			if np.sqrt(np.mean(frame ** 2)) > self.silence_threshold:
				start = max(0, i - frame_size)
				return audio[start:]

		return np.array([], dtype=np.float32)


# ─── Voice Interface ────────────────────────────────────────────

class VoiceInterface:
	"""
	Voice-based chat interface.

	Replaces the text CLI REPL with a spoken conversation loop.
	Same brain + conversation modules — only I/O changes.

	When a wake word is configured, uses openwakeword for reliable
	detection on a continuous audio stream — no words get dropped.
	"""

	def __init__(self, config: dict):
		self.config = config
		self.silence_timeout = config.get("silence_timeout", 2.0)

		# ── STT (faster-whisper) ──
		stt_model = config.get("stt_model", "base.en")
		stt_device = config.get("stt_device", "auto")
		compute_type = config.get("stt_compute_type", "int8")
		print(f"[voice] Loading whisper model '{stt_model}'...")
		self.whisper = WhisperModel(
			stt_model,
			device=stt_device,
			compute_type=compute_type,
		)

		# ── TTS ──
		self.tts = get_tts_backend(config)

		# ── Mic (for non-wake-word listening) ──
		self.recorder = MicRecorder(
			silence_threshold=config.get("silence_threshold", 0.005),
			silence_timeout=self.silence_timeout,
			pause_timeout=config.get("pause_timeout", 1.5),
			min_duration=config.get("min_record_duration", 1.0),
			max_duration=config.get("max_record_duration", 30.0),
		)

		# ── Auto-calibrate mic to room noise ──
		if config.get("auto_calibrate", True):
			calibrated_threshold = self.recorder.calibrate(
				duration=config.get("calibrate_duration", 2.0),
				multiplier=config.get("calibrate_multiplier", 2.5),
			)
		else:
			calibrated_threshold = config.get("silence_threshold", 0.005)

		# ── Wake word detector ──
		wake_word = config.get("wake_word", None)
		self.wake_ack = config.get("wake_acknowledgment", "Yes?")
		if wake_word:
			oww_model = config.get("oww_model", "hey_jarvis")
			oww_threshold = config.get("oww_threshold", 0.5)
			self.wake_detector = WakeWordDetector(
				model_name=oww_model,
				threshold=oww_threshold,
				silence_threshold=calibrated_threshold,
				silence_timeout=self.silence_timeout,
				pause_timeout=config.get("pause_timeout", 1.5),
				grace_period=config.get("grace_period", 1.0),
				min_command_duration=config.get("min_command_duration", 0.5),
				max_duration=config.get("max_record_duration", 30.0),
			)
		else:
			self.wake_detector = None

		print("[voice] Voice interface ready.\n")

	def transcribe(self, audio: np.ndarray) -> str | None:
		"""Transcribe a numpy audio array with whisper."""
		if len(audio) == 0:
			return None

		# Normalize audio amplitude — boost quiet speech so whisper
		# gets a strong signal regardless of mic gain or distance
		peak = np.max(np.abs(audio))
		if peak > 0:
			# Scale so peak is at 0.95 (leave a tiny bit of headroom)
			audio = audio * (0.95 / peak)

		segments, _info = self.whisper.transcribe(
			audio,
			beam_size=5,
			language="en",
			vad_filter=False,
		)

		text = " ".join(seg.text for seg in segments).strip()
		return text if text else None

	def listen(self) -> str | None:
		"""Record from mic and transcribe. Returns text or None."""
		audio = self.recorder.record()
		return self.transcribe(audio)

	def speak(self, text: str):
		"""Speak text aloud via TTS."""
		try:
			self.tts.speak(text)
		except Exception as e:
			print(f"[voice] TTS error: {e}")
			print(f"[voice] (text was: {text})")

	def _process_and_respond(self, user_text: str, brain: Brain, conversation: Conversation) -> bool:
		"""
		Process a user utterance and speak the response.
		Returns False if the user said an exit phrase, True otherwise.
		"""
		cleaned = user_text.lower().strip().rstrip(".!?")
		if cleaned in {"quit", "exit", "goodbye", "stop", "bye"}:
			self.speak("Goodbye!")
			print("Goodbye!")
			return False

		conversation.add_user_message(user_text)
		messages = conversation.get_messages()

		print("🤖 Thinking...", end="", flush=True)
		response = brain.chat(messages)
		print(f"\r\033[K🤖 Assistant: {response}\n")

		conversation.add_assistant_message(response)
		self.speak(response)
		return True

	def run(self, brain: Brain, conversation: Conversation):
		"""
		Main voice REPL loop.

		Three modes:
		  1. Wake word mode — waiting for "Hey Jarvis"
		  2. Conversation mode — mic stays open continuously,
		     no wake word needed until timeout
		  3. Always-on mode — no wake word configured

		After each interaction, keeps the mic stream open for
		follow-up questions. Falls back to wake word after
		conversation_timeout seconds of silence.
		"""
		import time

		conversation_timeout = self.config.get("conversation_timeout", 15.0)

		print("=" * 50)
		print("  Local LLM Assistant — Voice Mode")
		print(f"  Model: {brain.model}")
		if self.wake_detector:
			print(f"  Wake word: \"{self.wake_detector.model_key}\"")
			print(f"  Conversation timeout: {conversation_timeout}s")
		print("  Say 'quit' or 'goodbye' to exit")
		print("  Ctrl+C also works")
		print("=" * 50)
		print()

		self.speak("Ready.")

		while True:
			try:
				# ── Phase 1: Get the first utterance ──
				if self.wake_detector:
					print("💤 Waiting for wake word...", end="", flush=True)

					command_audio = self.wake_detector.wait_for_wake_word_and_capture()

					if command_audio is None:
						print("\r\033[K", end="", flush=True)
						continue

					print("\r\033[K⚡ Wake word detected!")

					if len(command_audio) > 0:
						user_text = self.transcribe(command_audio)
						if not user_text:
							print("  (couldn't transcribe)")
							continue
						print(f"🎤 You: {user_text}")
					else:
						# Two-step
						self.speak(self.wake_ack)
						print("🎤 Listening...", end="", flush=True)
						user_text = self.listen()
						if user_text is None:
							print(" (nothing heard)")
							continue
						print(f"\r\033[K🎤 You: {user_text}")
				else:
					# Always-on mode
					print("🎤 Listening...", end="", flush=True)
					user_text = self.listen()
					if user_text is None:
						print(" (nothing heard)")
						continue
					print(f"\r\033[K🎤 You: {user_text}")

				# ── Phase 2: Process and enter conversation mode ──
				if not self._process_and_respond(user_text, brain, conversation):
					break  # exit phrase

				# If no wake word, just loop back to outer listen
				if not self.wake_detector:
					continue

				# ── Phase 3: Conversation mode — persistent mic stream ──
				with sd.InputStream(
					samplerate=self.recorder.sample_rate,
					channels=self.recorder.channels,
					dtype="float32",
					blocksize=self.recorder.chunk_size,
				) as mic_stream:
					last_interaction = time.time()

					while True:
						elapsed = time.time() - last_interaction
						remaining = conversation_timeout - elapsed
						if remaining <= 0:
							print("💤 Conversation timed out, back to wake word mode.\n")
							break

						print(f"\r\033[K🎤 Listening... ({int(remaining)}s)", end="", flush=True)

						# Record from the SAME open stream — no mic gaps
						audio = self.recorder.record_from_stream(mic_stream)

						if len(audio) == 0:
							# Silence — loop and check timeout
							continue

						user_text = self.transcribe(audio)
						if not user_text:
							continue

						print(f"\r\033[K🎤 You: {user_text}")

						if not self._process_and_respond(user_text, brain, conversation):
							return  # exit phrase — end entirely

						# Reset conversation timer
						last_interaction = time.time()

			except KeyboardInterrupt:
				print("\nGoodbye!")
				self.speak("Goodbye!")
				break
			except Exception as e:
				print(f"\n[voice] Error: {e}")
				continue

	def get_context(self) -> str | None:
		"""Context provider — reserved for future use (e.g. ambient audio)."""
		return None