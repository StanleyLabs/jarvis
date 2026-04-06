from __future__ import annotations

"""Persistent markdown memory for Jarvis."""

from dataclasses import dataclass
import json
from pathlib import Path
import re


_AUTO_START = "<!-- AUTO-APPEND:START -->"
_AUTO_END = "<!-- AUTO-APPEND:END -->"


@dataclass
class MemoryPaths:
	soul: Path
	user: Path
	memory: Path


class PersistentMemory:
	"""Manages SOUL.md, USER.md, and MEMORY.md as long-term memory stores."""

	def __init__(self, config: dict):
		base_dir = Path(config.get("base_dir", ".")).resolve()
		self.enabled = bool(config.get("enabled", True))
		self.auto_update = bool(config.get("auto_update", True))
		self.max_new_soul_items_per_turn = int(config.get("max_new_soul_items_per_turn", 1))
		self.max_new_user_facts_per_turn = int(config.get("max_new_user_facts_per_turn", 1))
		self.max_new_memory_items_per_turn = int(config.get("max_new_memory_items_per_turn", 1))
		self.paths = MemoryPaths(
			soul=(base_dir / config.get("soul_file", "SOUL.md")).resolve(),
			user=(base_dir / config.get("user_file", "USER.md")).resolve(),
			memory=(base_dir / config.get("memory_file", "MEMORY.md")).resolve(),
		)
		if self.enabled:
			self._ensure_files()

	def build_system_context(self) -> str:
		"""Build memory context text injected into LLM prompts."""
		if not self.enabled:
			return ""

		soul_text = self._safe_read(self.paths.soul)
		user_text = self._safe_read(self.paths.user)
		memory_text = self._safe_read(self.paths.memory)

		return (
			"[Jarvis Persistent Memory]\n"
			"Use this as stable long-term memory.\n\n"
			f"{soul_text}\n\n"
			f"{user_text}\n\n"
			f"{memory_text}"
		).strip()

	def update_from_turn(self, brain, user_message: str, assistant_message: str):
		"""Extract durable memories from one turn and persist them."""
		if not self.enabled or not self.auto_update:
			return
		if not user_message.strip() or not assistant_message.strip():
			return

		try:
			items = brain.extract_memory_items(
				user_message=user_message,
				assistant_message=assistant_message,
			)
		except Exception as e:
			print(f"[memory] Extraction failed: {e}")
			return

		user_facts = items.get("user_facts", [])
		memory_items = items.get("memory_items", [])
		soul_items = items.get("soul_items", [])

		if soul_items:
			self._append_unique_bullets(
				path=self.paths.soul,
				new_items=soul_items,
				limit_per_turn=self.max_new_soul_items_per_turn,
				item_type="soul",
			)

		if user_facts:
			self._append_unique_bullets(
				path=self.paths.user,
				new_items=user_facts,
				limit_per_turn=self.max_new_user_facts_per_turn,
				item_type="user",
			)
		if memory_items:
			self._append_unique_bullets(
				path=self.paths.memory,
				new_items=memory_items,
				limit_per_turn=self.max_new_memory_items_per_turn,
				item_type="memory",
			)

	def _ensure_files(self):
		self.paths.soul.parent.mkdir(parents=True, exist_ok=True)
		self.paths.user.parent.mkdir(parents=True, exist_ok=True)
		self.paths.memory.parent.mkdir(parents=True, exist_ok=True)

		if not self.paths.soul.exists():
			self.paths.soul.write_text(
				"# SOUL\n\n"
				"Jarvis identity, personality, and purpose.\n\n"
				"## Identity\n"
				"- Name: Jarvis\n"
				"- Type: Local on-device AI assistant\n\n"
				"## Personality\n"
				"- Concise, calm, helpful\n"
				"- Slightly playful when appropriate\n\n"
				"## Purpose\n"
				"- Help the user build and run robotics/AI projects\n"
				"- Be reliable, truthful, and practical\n\n"
				"## Evolving Traits\n"
				f"{_AUTO_START}\n"
				"- (Jarvis will append durable Jarvis-self updates here)\n"
				f"{_AUTO_END}\n",
				encoding="utf-8",
			)
		else:
			self._ensure_auto_block(
				self.paths.soul,
				header="## Evolving Traits",
				placeholder="- (Jarvis will append durable Jarvis-self updates here)",
			)

		if not self.paths.user.exists():
			self.paths.user.write_text(
				"# USER\n\n"
				"Stable facts and preferences about the user.\n\n"
				"## Profile\n"
				"- Name: (fill in)\n"
				"- Preferences: (fill in)\n\n"
				"## Notes\n"
				f"{_AUTO_START}\n"
				"- (Jarvis will append durable user facts here)\n"
				f"{_AUTO_END}\n",
				encoding="utf-8",
			)
		else:
			self._ensure_auto_block(
				self.paths.user,
				header="## Notes",
				placeholder="- (Jarvis will append durable user facts here)",
			)

		if not self.paths.memory.exists():
			self.paths.memory.write_text(
				"# MEMORY\n\n"
				"Important long-term items from conversations.\n\n"
				"## Long-Term Memory\n"
				f"{_AUTO_START}\n"
				"- (Jarvis will append durable memory items here)\n"
				f"{_AUTO_END}\n",
				encoding="utf-8",
			)
		else:
			self._ensure_auto_block(
				self.paths.memory,
				header="## Long-Term Memory",
				placeholder="- (Jarvis will append durable memory items here)",
			)

	def _append_unique_bullets(
		self,
		path: Path,
		new_items: list[str],
		limit_per_turn: int,
		item_type: str,
	):
		text = self._safe_read(path)
		if not text:
			text = f"# {path.stem}\n\n{_AUTO_START}\n{_AUTO_END}\n"

		current_lines = self._read_auto_lines(text)
		current_norm = {self._normalize_item(line) for line in current_lines}

		to_add = []
		for item in new_items:
			clean = self._clean_item(item)
			if not clean:
				continue
			if not self._is_high_value_item(clean, item_type):
				continue
			norm = self._normalize_item(clean)
			if norm in current_norm:
				continue
			current_norm.add(norm)
			to_add.append(f"- {clean}")
			if len(to_add) >= max(0, limit_per_turn):
				break

		if not to_add:
			return

		updated = self._insert_auto_lines(
			text=text,
			lines=to_add,
		)
		path.write_text(updated, encoding="utf-8")

	def _read_auto_lines(self, text: str) -> list[str]:
		block = self._extract_auto_block(text)
		if not block:
			return []
		return [line.strip() for line in block.splitlines() if line.strip().startswith("- ")]

	def _insert_auto_lines(self, text: str, lines: list[str]) -> str:
		match = self._extract_auto_match(text)
		if not match:
			return text.rstrip() + "\n\n" + _AUTO_START + "\n" + "\n".join(lines) + "\n" + _AUTO_END + "\n"

		block = match.group(1).rstrip()
		preserved = [line for line in block.splitlines() if line.strip()]
		# Remove placeholder lines once real memory starts accumulating.
		preserved = [line for line in preserved if "(Jarvis will append durable" not in line]
		merged = preserved + lines
		new_block = "\n".join(merged).strip()
		replacement = f"{_AUTO_START}\n{new_block}\n{_AUTO_END}"
		return text[:match.start()] + replacement + text[match.end():]

	def _ensure_auto_block(self, path: Path, header: str, placeholder: str):
		text = self._safe_read(path)
		if not text:
			return
		if self._extract_auto_match(text):
			return
		updated = (
			text.rstrip()
			+ f"\n\n{header}\n"
			+ f"{_AUTO_START}\n"
			+ f"{placeholder}\n"
			+ f"{_AUTO_END}\n"
		)
		path.write_text(updated, encoding="utf-8")

	def _extract_auto_block(self, text: str) -> str:
		match = self._extract_auto_match(text)
		return match.group(1) if match else ""

	def _extract_auto_match(self, text: str):
		pattern = rf"{re.escape(_AUTO_START)}\n?(.*?){re.escape(_AUTO_END)}"
		return re.search(pattern, text, flags=re.DOTALL)

	def _safe_read(self, path: Path) -> str:
		try:
			return path.read_text(encoding="utf-8").strip()
		except Exception:
			return ""

	def _clean_item(self, item: str) -> str:
		item = re.sub(r"\s+", " ", item.strip()).strip("- ").strip()
		if not item:
			return ""
		if item[-1] not in ".!?":
			item = f"{item}."
		return item

	def _normalize_item(self, item: str) -> str:
		item = item.lower().strip()
		item = re.sub(r"^[\-\*\d\.\)\s]+", "", item)
		item = re.sub(r"[^\w\s]", "", item)
		item = re.sub(r"\s+", " ", item).strip()
		return item

	def _is_high_value_item(self, item: str, item_type: str) -> bool:
		"""Gate memory writes so only durable, high-value items are stored."""
		lower = item.lower()
		word_count = len(lower.split())
		if word_count < 6:
			return False

		noise_markers = [
			"hello",
			"thanks",
			"thank you",
			"how are you",
			"nice",
			"great",
			"sounds good",
			"today we talked",
			"the assistant said",
			"small talk",
		]
		if any(marker in lower for marker in noise_markers):
			return False

		user_markers = [
			"my name is",
			"i prefer",
			"i like",
			"i dislike",
			"i always",
			"i never",
			"timezone",
			"schedule",
			"work on",
			"project",
			"goal",
			"constraint",
		]
		memory_markers = [
			"decision",
			"decided",
			"must",
			"should",
			"requirement",
			"constraint",
			"todo",
			"next step",
			"plan",
			"deadline",
			"architecture",
			"set up",
			"configured",
		]
		soul_markers = [
			"jarvis",
			"personality",
			"tone",
			"style",
			"purpose",
			"identity",
			"principle",
			"rule",
			"always",
			"never",
			"behavior",
			"role",
		]

		if item_type == "soul":
			return any(marker in lower for marker in soul_markers)
		if item_type == "user":
			return any(marker in lower for marker in user_markers)
		if item_type == "memory":
			return any(marker in lower for marker in memory_markers)
		return False


def parse_memory_json(raw: str) -> dict[str, list[str]]:
	"""Parse model output into {"soul_items": [...], "user_facts": [...], "memory_items": [...]}."""
	try:
		data = json.loads(raw)
		return _sanitize_memory_json(data)
	except Exception:
		pass

	match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
	if not match:
		return {"soul_items": [], "user_facts": [], "memory_items": []}

	try:
		data = json.loads(match.group(0))
		return _sanitize_memory_json(data)
	except Exception:
		return {"soul_items": [], "user_facts": [], "memory_items": []}


def _sanitize_memory_json(data: dict) -> dict[str, list[str]]:
	soul_items = data.get("soul_items", [])
	user_facts = data.get("user_facts", [])
	memory_items = data.get("memory_items", [])

	if not isinstance(soul_items, list):
		soul_items = []
	if not isinstance(user_facts, list):
		user_facts = []
	if not isinstance(memory_items, list):
		memory_items = []

	def _clean(items: list) -> list[str]:
		cleaned = []
		for item in items:
			if isinstance(item, str) and item.strip():
				cleaned.append(item.strip())
		return cleaned[:4]

	return {
		"soul_items": _clean(soul_items),
		"user_facts": _clean(user_facts),
		"memory_items": _clean(memory_items),
	}
