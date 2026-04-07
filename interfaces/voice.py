from __future__ import annotations

"""Voice interface — STT, mic recording, wake word detection, and voice conversation loop."""

import platform
import time
from collections import deque

import numpy as np
import sounddevice as sd

from core.agent import AgentExecutor
from core.brain import Brain
from core.conversation import Conversation
from interfaces.tts import get_tts_backend

# faster-whisper model names → mlx-community HuggingFace repos
_MLX_MODELS = {
	"tiny": "mlx-community/whisper-tiny-mlx",
	"tiny.en": "mlx-community/whisper-tiny.en-mlx",
	"base": "mlx-community/whisper-base-mlx",
	"base.en": "mlx-community/whisper-base.en-mlx",
	"small": "mlx-community/whisper-small-mlx",
	"small.en": "mlx-community/whisper-small.en-mlx",
	"medium": "mlx-community/whisper-medium-mlx",
	"medium.en": "mlx-community/whisper-medium.en-mlx",
	"large": "mlx-community/whisper-large-v3-mlx",
	"large-v3": "mlx-community/whisper-large-v3-mlx",
	"turbo": "mlx-community/whisper-turbo",
}


# ─── Microphone Recording ───────────────────────────────────────

class MicRecorder:
	"""Records audio from the microphone with energy-based silence detection."""

	def __init__(
		self,
		sample_rate: int = 16000,
		channels: int = 1,
		silence_threshold: float = 0.005,
		max_auto_silence_threshold: float = 0.03,
		silence_timeout: float = 2.0,
		pause_timeout: float = 1.5,
		min_duration: float = 1.0,
		max_duration: float = 30.0,
		chunk_duration: float = 0.1,
	):
		self.sample_rate = sample_rate
		self.channels = channels
		self.silence_threshold = silence_threshold
		self.max_auto_silence_threshold = max_auto_silence_threshold
		self.silence_timeout = silence_timeout
		self.pause_timeout = pause_timeout
		self.min_duration = min_duration
		self.max_duration = max_duration
		self.chunk_size = int(sample_rate * chunk_duration)

	def calibrate(self, duration: float = 2.0, multiplier: float = 2.5):
		"""Measure ambient noise and set silence_threshold automatically."""
		print(f"[mic] Calibrating... (be quiet for {duration:.0f}s)", end="", flush=True)

		num_chunks = int(duration * self.sample_rate / self.chunk_size)
		energies = []

		with sd.InputStream(
			samplerate=self.sample_rate, channels=self.channels,
			dtype="float32", blocksize=self.chunk_size,
		) as stream:
			for _ in range(num_chunks):
				audio_chunk, _ = stream.read(self.chunk_size)
				energies.append(np.sqrt(np.mean(audio_chunk ** 2)))

		noise_floor = float(np.mean(energies))
		noise_peak = float(np.max(energies))
		# Robust peak avoids a one-off transient (cough/bump) setting threshold too high.
		robust_peak = float(np.percentile(energies, 95))
		old_threshold = self.silence_threshold
		raw_threshold = robust_peak * multiplier
		self.silence_threshold = min(
			max(raw_threshold, 0.002),
			self.max_auto_silence_threshold,
		)

		print(f"\r\033[K[mic] Calibrated: noise floor={noise_floor:.5f}, "
			  f"peak={noise_peak:.5f}, robust_peak={robust_peak:.5f}, "
			  f"threshold={self.silence_threshold:.5f} "
			  f"(was {old_threshold:.5f})")

		return self.silence_threshold

	def record(self) -> np.ndarray:
		"""Record from the mic until the user stops speaking."""
		with sd.InputStream(
			samplerate=self.sample_rate, channels=self.channels,
			dtype="float32", blocksize=self.chunk_size,
		) as stream:
			return self.record_from_stream(stream)

	def record_from_stream(self, stream) -> np.ndarray:
		"""Record from an already-open InputStream until speech ends."""
		chunks = []
		silent_chunks = 0
		speech_started = False
		recorded_chunks = 0

		max_chunks = int(self.max_duration * self.sample_rate / self.chunk_size)
		silence_limit = int(self.silence_timeout * self.sample_rate / self.chunk_size)
		pause_limit = int(self.pause_timeout * self.sample_rate / self.chunk_size)
		min_chunks = int(self.min_duration * self.sample_rate / self.chunk_size)

		for _ in range(max_chunks):
			audio_chunk, _ = stream.read(self.chunk_size)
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
				if recorded_chunks >= min_chunks and silent_chunks >= pause_limit:
					break
			else:
				silent_chunks += 1
				if silent_chunks >= silence_limit:
					break

		if not chunks:
			return np.array([], dtype=np.float32)

		return np.concatenate(chunks, axis=0).flatten()


# ─── Wake Word Detection ────────────────────────────────────────

class WakeWordDetector:
	"""Detects a wake word on a continuous audio stream, then captures command audio."""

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

		openwakeword.utils.download_models([model_name])
		self.oww = OWWModel(wakeword_models=[model_name])
		self.model_key = list(self.oww.models.keys())[0]
		self.threshold = threshold
		self.sample_rate = sample_rate
		self.silence_threshold = silence_threshold
		self.silence_timeout = silence_timeout
		self.pause_timeout = pause_timeout
		self.grace_period = grace_period
		self.min_command_duration = min_command_duration
		self.max_duration = max_duration
		self.chunk_size = 1280  # openwakeword expects ~80ms chunks at 16kHz

		print(f"[wake] Loaded model: {self.model_key} (threshold={threshold})")

	def wait_for_wake_word_and_capture(self) -> np.ndarray | None:
		"""Block until wake word, then record command audio.
		Returns audio array, empty array (two-step mode), or None (timeout)."""
		command_chunks = []
		saved_pre_buffer = []
		wake_detected = False
		silent_chunks = 0
		speech_after_wake = False
		chunks_since_wake = 0
		speech_chunks = 0

		max_chunks = int(self.max_duration * self.sample_rate / self.chunk_size)
		grace_chunks = int(self.grace_period * self.sample_rate / self.chunk_size)
		silence_limit = int(self.silence_timeout * self.sample_rate / self.chunk_size)
		pause_limit = int(self.pause_timeout * self.sample_rate / self.chunk_size)
		min_cmd_chunks = int(self.min_command_duration * self.sample_rate / self.chunk_size)

		pre_buffer = deque(maxlen=6)  # ~480ms at 80ms/chunk

		with sd.InputStream(
			samplerate=self.sample_rate, channels=1,
			dtype="int16", blocksize=self.chunk_size,
		) as stream:
			for _ in range(max_chunks):
				audio_chunk, _ = stream.read(self.chunk_size)
				audio_flat = audio_chunk.flatten()
				audio_f32 = audio_flat.astype(np.float32) / 32767.0

				if not wake_detected:
					pre_buffer.append(audio_f32.copy())
					prediction = self.oww.predict(audio_flat)

					if prediction[self.model_key] > self.threshold:
						wake_detected = True
						self.oww.reset()
						saved_pre_buffer = list(pre_buffer)
						pre_buffer.clear()

				if wake_detected:
					chunks_since_wake += 1
					energy = np.sqrt(np.mean(audio_f32 ** 2))

					if energy > self.silence_threshold:
						if not speech_after_wake:
							speech_after_wake = True
							command_chunks.extend(saved_pre_buffer)
							saved_pre_buffer = []
						silent_chunks = 0
						speech_chunks += 1
						command_chunks.append(audio_f32.copy())
					elif speech_after_wake:
						silent_chunks += 1
						command_chunks.append(audio_f32.copy())
						if speech_chunks >= min_cmd_chunks and silent_chunks >= pause_limit:
							break
					else:
						silent_chunks += 1
						if chunks_since_wake <= grace_chunks:
							continue
						if silent_chunks >= silence_limit:
							break

		if not wake_detected:
			return None

		if not speech_after_wake:
			return np.array([], dtype=np.float32)

		# Trim leading silence
		audio = np.concatenate(command_chunks, axis=0).flatten()
		for i in range(0, len(audio) - self.chunk_size, self.chunk_size):
			frame = audio[i:i + self.chunk_size]
			if np.sqrt(np.mean(frame ** 2)) > self.silence_threshold:
				return audio[max(0, i - self.chunk_size):]

		return np.array([], dtype=np.float32)


# ─── Voice Interface ────────────────────────────────────────────

class VoiceInterface:
	"""Voice-based chat interface using STT + TTS + optional wake word."""

	def __init__(self, config: dict):
		self.config = config
		self.silence_timeout = config.get("silence_timeout", 2.0)
		self.max_tts_chars = int(config.get("max_tts_chars", 420))

		# Audio device override (needed for Jetson / USB audio hardware)
		input_dev = config.get("audio_input_device")
		output_dev = config.get("audio_output_device")
		if input_dev is not None or output_dev is not None:
			sd.default.device = (input_dev, output_dev)
			print(f"[voice] Audio devices: input={input_dev}, output={output_dev}")

		# STT — auto-detect: mlx-whisper (Mac GPU) or faster-whisper (Jetson CUDA / CPU)
		stt_model = config.get("stt_model", "base.en")
		stt_backend = config.get("stt_backend", "auto")

		if stt_backend == "auto":
			if platform.system() == "Darwin":
				try:
					import mlx_whisper
					stt_backend = "mlx"
				except ImportError:
					stt_backend = "faster-whisper"
			else:
				stt_backend = "faster-whisper"
		elif stt_backend == "mlx" and platform.system() != "Darwin":
			print("[voice] Warning: mlx-whisper only works on macOS, falling back to faster-whisper")
			stt_backend = "faster-whisper"

		self.stt_backend = stt_backend

		if self.stt_backend == "mlx":
			import mlx_whisper
			self._mlx = mlx_whisper
			if "/" in stt_model:
				self._mlx_model = stt_model
			else:
				self._mlx_model = _MLX_MODELS.get(stt_model, f"mlx-community/whisper-{stt_model}-mlx")
			print(f"[voice] STT: mlx-whisper ({self._mlx_model}, Apple Silicon GPU)")
		else:
			from faster_whisper import WhisperModel
			print(f"[voice] Loading whisper model '{stt_model}'...")
			self.whisper = WhisperModel(
				stt_model,
				device=config.get("stt_device", "auto"),
				compute_type=config.get("stt_compute_type", "int8"),
			)

		# TTS
		self.tts = get_tts_backend(config)

		# Mic recorder
		self.recorder = MicRecorder(
			silence_threshold=config.get("silence_threshold", 0.005),
			max_auto_silence_threshold=config.get("max_auto_silence_threshold", 0.03),
			silence_timeout=self.silence_timeout,
			pause_timeout=config.get("pause_timeout", 1.5),
			min_duration=config.get("min_record_duration", 1.0),
			max_duration=config.get("max_record_duration", 30.0),
		)

		# Auto-calibrate mic
		if config.get("auto_calibrate", True):
			calibrated_threshold = self.recorder.calibrate(
				duration=config.get("calibrate_duration", 2.0),
				multiplier=config.get("calibrate_multiplier", 2.5),
			)
		else:
			calibrated_threshold = config.get("silence_threshold", 0.005)

		# Wake word detector
		self.wake_ack = config.get("wake_acknowledgment", "Yes?")
		wake_word = config.get("wake_word", None)
		if wake_word:
			self.wake_detector = WakeWordDetector(
				model_name=config.get("oww_model", "hey_jarvis"),
				threshold=config.get("oww_threshold", 0.5),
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
		"""Transcribe audio array with whisper. Returns text or None."""
		if len(audio) == 0:
			return None

		peak = np.max(np.abs(audio))
		if peak > 0:
			audio = audio * (0.95 / peak)

		if self.stt_backend == "mlx":
			result = self._mlx.transcribe(
				audio, path_or_hf_repo=self._mlx_model, language="en"
			)
			text = result["text"].strip()
		else:
			segments, _ = self.whisper.transcribe(
				audio, beam_size=5, language="en", vad_filter=False
			)
			text = " ".join(seg.text for seg in segments).strip()

		return text if text else None

	def listen(self) -> str | None:
		"""Record from mic and transcribe."""
		return self.transcribe(self.recorder.record())

	def speak(self, text: str):
		try:
			safe_text = (text or "").strip()
			if len(safe_text) > self.max_tts_chars:
				import re as _re
				endings = [
					m.end()
					for m in _re.finditer(r"[.!?](?:\s|$)", safe_text[: self.max_tts_chars + 1])
				]
				if endings:
					safe_text = safe_text[: endings[-1]].strip()
				else:
					safe_text = safe_text[: self.max_tts_chars].rsplit(" ", 1)[0].rstrip(".,;:—-") + "."
			self.tts.speak(safe_text)
		except Exception as e:
			print(f"[voice] TTS error: {e}")
			print(f"[voice] (text was: {text})")

	def _process_and_respond(
		self,
		user_text: str,
		brain: Brain,
		conversation: Conversation,
		agent: AgentExecutor | None = None,
	) -> bool:
		"""Process utterance and speak response. Returns False on exit phrase."""
		cleaned = user_text.lower().strip().rstrip(".!?")
		if cleaned in {"quit", "exit", "goodbye", "stop", "bye"}:
			self.speak("Goodbye!")
			print("Goodbye!")
			return False

		conversation.add_user_message(user_text)
		messages = conversation.get_messages()

		print("🤖 Thinking...", end="", flush=True)
		response = agent.run(messages) if agent else brain.chat(messages)
		print(f"\r\033[K🤖 Assistant: {response}\n")

		conversation.add_assistant_message(response)
		self.speak(response)
		return True

	def run(self, brain: Brain, conversation: Conversation, agent: AgentExecutor | None = None):
		"""Main voice loop. Supports wake word mode, conversation mode, and always-on mode."""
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
				# Get initial utterance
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
						self.speak(self.wake_ack)
						print("🎤 Listening...", end="", flush=True)
						user_text = self.listen()
						if user_text is None:
							print(" (nothing heard)")
							continue
						print(f"\r\033[K🎤 You: {user_text}")
				else:
					print("🎤 Listening...", end="", flush=True)
					user_text = self.listen()
					if user_text is None:
						print(" (nothing heard)")
						continue
					print(f"\r\033[K🎤 You: {user_text}")

				if not self._process_and_respond(user_text, brain, conversation, agent=agent):
					break

				if not self.wake_detector:
					continue

				# Conversation mode — keep mic open for follow-ups
				with sd.InputStream(
					samplerate=self.recorder.sample_rate, channels=self.recorder.channels,
					dtype="float32", blocksize=self.recorder.chunk_size,
				) as mic_stream:
					last_interaction = time.time()

					while True:
						remaining = conversation_timeout - (time.time() - last_interaction)
						if remaining <= 0:
							print("💤 Conversation timed out, back to wake word mode.\n")
							break

						print(f"\r\033[K🎤 Listening... ({int(remaining)}s)", end="", flush=True)

						audio = self.recorder.record_from_stream(mic_stream)
						if len(audio) == 0:
							continue

						user_text = self.transcribe(audio)
						if not user_text:
							continue

						print(f"\r\033[K🎤 You: {user_text}")

						if not self._process_and_respond(user_text, brain, conversation, agent=agent):
							return

						last_interaction = time.time()

			except KeyboardInterrupt:
				print("\nGoodbye!")
				self.speak("Goodbye!")
				break
			except Exception as e:
				print(f"\n[voice] Error: {e}")
				continue
