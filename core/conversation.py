from __future__ import annotations

"""Conversation manager — tracks chat history and injects context from perception modules."""

from core.persistent_memory import PersistentMemory


class Conversation:
	def __init__(self, config: dict, brain=None, memory_config: dict | None = None, runtime_state=None):
		self.max_history = config.get("max_history", 50)
		self.messages: list[dict] = []
		self._context_providers: list[callable] = []
		self._brain = brain
		self._pending_user_message = ""
		self._runtime_state = runtime_state
		self._memory = PersistentMemory(memory_config or {})
		if self._memory.enabled:
			self.register_context_provider(self._memory.build_system_context)
		if self._runtime_state and getattr(self._runtime_state, "enabled", False):
			self.register_context_provider(self._runtime_state.build_system_context)

	def add_user_message(self, content: str):
		self.messages.append({"role": "user", "content": content})
		self._pending_user_message = content
		if self._runtime_state and getattr(self._runtime_state, "enabled", False):
			self._runtime_state.touch_activity()
		self._trim()

	def add_assistant_message(self, content: str):
		self.messages.append({"role": "assistant", "content": content})
		self._trim()
		if self._brain and self._memory.enabled:
			self._memory.update_from_turn(
				brain=self._brain,
				user_message=self._pending_user_message,
				assistant_message=content,
			)
		if self._runtime_state and getattr(self._runtime_state, "enabled", False):
			self._runtime_state.mark_post_response()
		self._pending_user_message = ""

	def register_context_provider(self, provider: callable):
		"""Register a callable that returns context strings (e.g. camera.get_scene_description).
		Called before each LLM request; output is prepended as a system context message."""
		self._context_providers.append(provider)

	def get_messages(self) -> list[dict]:
		"""Build the message list for the LLM, including injected context."""
		context_parts = []
		for provider in self._context_providers:
			try:
				ctx = provider()
				if ctx:
					context_parts.append(ctx)
			except Exception as e:
				print(f"[conversation] Context provider error: {e}")

		messages = []
		if context_parts:
			messages.append({
				"role": "system",
				"content": "[Current context]\n" + "\n".join(context_parts)
			})
		messages.extend(self.messages)
		return messages

	def clear(self):
		self.messages.clear()
		self._pending_user_message = ""

	def _trim(self):
		if len(self.messages) > self.max_history:
			self.messages = self.messages[-self.max_history:]
