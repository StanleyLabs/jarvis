from __future__ import annotations

"""Runtime state tracking for startup awareness and uptime context."""

import atexit
from datetime import datetime, timezone
from pathlib import Path
import re


_STATE_START = "<!-- RUNTIME-STATE:START -->"
_STATE_END = "<!-- RUNTIME-STATE:END -->"


class RuntimeState:
	"""Tracks activation count, uptime, and inactivity between runs."""

	def __init__(self, config: dict, memory_config: dict | None = None):
		self.enabled = bool(config.get("enabled", True))
		if not self.enabled:
			return

		mem_cfg = memory_config or {}
		base_dir = Path(config.get("base_dir", mem_cfg.get("base_dir", "memory"))).resolve()
		self.file_path = (base_dir / config.get("runtime_file", "RUNTIME.md")).resolve()
		self.inactivity_notice_hours = float(config.get("inactivity_notice_hours", 6.0))

		self.file_path.parent.mkdir(parents=True, exist_ok=True)
		self._state = self._load_state()
		self.started_at = datetime.now(timezone.utc)

		prior_activations = int(self._state.get("activation_count", "0") or "0")
		last_seen_dt = self._parse_dt(self._state.get("last_seen_at", ""))
		self.first_activation_this_run = prior_activations == 0
		self.pending_first_activation_ack = self.first_activation_this_run

		self.inactive_seconds_before_start = None
		if last_seen_dt is not None:
			self.inactive_seconds_before_start = max(
				0,
				int((self.started_at - last_seen_dt).total_seconds()),
			)
		self.pending_inactivity_ack = (
			self.inactive_seconds_before_start is not None
			and self.inactive_seconds_before_start >= int(self.inactivity_notice_hours * 3600)
		)

		self._state["activation_count"] = str(prior_activations + 1)
		self._state.setdefault("first_started_at", self._iso(self.started_at))
		self._state["last_started_at"] = self._iso(self.started_at)
		self._state["last_seen_at"] = self._iso(self.started_at)
		self._save_state()

		atexit.register(self._on_exit)

	def build_system_context(self) -> str:
		"""Provide runtime context for the model on each turn."""
		if not self.enabled:
			return ""

		uptime = self._format_duration(self.get_uptime_seconds())
		activation_count = self._state.get("activation_count", "1")
		lines = [
			"[Jarvis Runtime State]",
			"You are an AI assistant. Stay truthful about being AI; do not claim biological consciousness.",
			"Adopt a human-like, emotionally aware conversational style when appropriate.",
			f"Activation count: {activation_count}",
			f"Current session uptime: {uptime}",
		]

		if self.pending_first_activation_ack:
			lines.append(
				"This is your first activation ever. Briefly acknowledge first boot in a natural way once."
			)
		elif self.pending_inactivity_ack and self.inactive_seconds_before_start is not None:
			inactive = self._format_duration(self.inactive_seconds_before_start)
			lines.append(
				f"You were inactive for about {inactive} before this session. Briefly acknowledge the gap once."
			)

		return "\n".join(lines)

	def touch_activity(self):
		"""Persist latest activity timestamp."""
		if not self.enabled:
			return
		now = datetime.now(timezone.utc)
		self._state["last_seen_at"] = self._iso(now)
		self._save_state()

	def mark_post_response(self):
		"""Clear one-time startup acknowledgements after assistant responds."""
		if not self.enabled:
			return
		self.pending_first_activation_ack = False
		self.pending_inactivity_ack = False
		self.touch_activity()

	def get_uptime_seconds(self) -> int:
		if not self.enabled:
			return 0
		return max(0, int((datetime.now(timezone.utc) - self.started_at).total_seconds()))

	def _on_exit(self):
		if not self.enabled:
			return
		now = datetime.now(timezone.utc)
		self._state["last_shutdown_at"] = self._iso(now)
		self._state["last_seen_at"] = self._iso(now)
		self._save_state()

	def _load_state(self) -> dict[str, str]:
		if not self.file_path.exists():
			self._write_runtime_file(
				{
					"activation_count": "0",
					"first_started_at": "",
					"last_started_at": "",
					"last_seen_at": "",
					"last_shutdown_at": "",
				}
			)
			return {
				"activation_count": "0",
				"first_started_at": "",
				"last_started_at": "",
				"last_seen_at": "",
				"last_shutdown_at": "",
			}

		text = self.file_path.read_text(encoding="utf-8")
		match = re.search(
			rf"{re.escape(_STATE_START)}\n?(.*?){re.escape(_STATE_END)}",
			text,
			flags=re.DOTALL,
		)
		if not match:
			state = {
				"activation_count": "0",
				"first_started_at": "",
				"last_started_at": "",
				"last_seen_at": "",
				"last_shutdown_at": "",
			}
			self._write_runtime_file(state)
			return state

		state: dict[str, str] = {}
		for line in match.group(1).splitlines():
			line = line.strip()
			if not line or ":" not in line:
				continue
			key, value = line.split(":", 1)
			state[key.strip()] = value.strip()

		state.setdefault("activation_count", "0")
		state.setdefault("first_started_at", "")
		state.setdefault("last_started_at", "")
		state.setdefault("last_seen_at", "")
		state.setdefault("last_shutdown_at", "")
		return state

	def _save_state(self):
		self._write_runtime_file(self._state)

	def _write_runtime_file(self, state: dict[str, str]):
		content = (
			"# RUNTIME\n\n"
			"Operational runtime state for Jarvis (first boot, uptime continuity, inactivity gaps).\n\n"
			"## Current Snapshot\n"
			f"- Activation count: {state.get('activation_count', '0')}\n"
			f"- First started at (UTC): {state.get('first_started_at', '') or '(not started yet)'}\n"
			f"- Last started at (UTC): {state.get('last_started_at', '') or '(not started yet)'}\n"
			f"- Last seen at (UTC): {state.get('last_seen_at', '') or '(not started yet)'}\n"
			f"- Last shutdown at (UTC): {state.get('last_shutdown_at', '') or '(not recorded yet)'}\n\n"
			"## Machine State (do not edit manually)\n"
			f"{_STATE_START}\n"
			f"activation_count: {state.get('activation_count', '0')}\n"
			f"first_started_at: {state.get('first_started_at', '')}\n"
			f"last_started_at: {state.get('last_started_at', '')}\n"
			f"last_seen_at: {state.get('last_seen_at', '')}\n"
			f"last_shutdown_at: {state.get('last_shutdown_at', '')}\n"
			f"{_STATE_END}\n"
		)
		self.file_path.write_text(content, encoding="utf-8")

	def _parse_dt(self, text: str) -> datetime | None:
		if not text:
			return None
		try:
			return datetime.fromisoformat(text.replace("Z", "+00:00"))
		except Exception:
			return None

	def _iso(self, dt: datetime) -> str:
		return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

	def _format_duration(self, seconds: int) -> str:
		if seconds < 60:
			return f"{seconds}s"
		minutes, sec = divmod(seconds, 60)
		if minutes < 60:
			return f"{minutes}m {sec}s"
		hours, minutes = divmod(minutes, 60)
		if hours < 24:
			return f"{hours}h {minutes}m"
		days, hours = divmod(hours, 24)
		return f"{days}d {hours}h"
