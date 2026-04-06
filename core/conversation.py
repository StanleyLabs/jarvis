from __future__ import annotations

"""Conversation manager — tracks chat history and injects context from perception modules."""


class Conversation:
	def __init__(self, config: dict):
		self.max_history = config.get("max_history", 50)
		self.messages: list[dict] = []
		self._context_providers: list[callable] = []

	def add_user_message(self, content: str):
		self.messages.append({"role": "user", "content": content})
		self._trim()

	def add_assistant_message(self, content: str):
		self.messages.append({"role": "assistant", "content": content})
		self._trim()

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

	def _trim(self):
		if len(self.messages) > self.max_history:
			self.messages = self.messages[-self.max_history:]
