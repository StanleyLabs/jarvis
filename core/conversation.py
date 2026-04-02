from __future__ import annotations

"""
Conversation manager — tracks chat history and injects context
from other modules (camera, etc.) into the message stream.
"""


class Conversation:
	def __init__(self, config: dict):
		self.max_history = config.get("max_history", 50)
		self.trim_strategy = config.get("trim_strategy", "sliding_window")
		self.messages: list[dict] = []
		self._context_providers: list[callable] = []

	def add_user_message(self, content: str):
		"""Add a user message to history."""
		self.messages.append({"role": "user", "content": content})
		self._trim()

	def add_assistant_message(self, content: str):
		"""Add an assistant response to history."""
		self.messages.append({"role": "assistant", "content": content})
		self._trim()

	def register_context_provider(self, provider: callable):
		"""
		Register a function that returns context strings.

		This is how other modules (camera, sensors, etc.) inject
		information into the conversation. The provider is called
		before each LLM request and its output is prepended as
		a system-style context message.

		Args:
			provider: A callable that returns a string or None.
					  Example: camera.get_scene_description
		"""
		self._context_providers.append(provider)

	def get_messages(self) -> list[dict]:
		"""
		Build the message list for the LLM, including any
		injected context from registered providers.
		"""
		context_parts = []
		for provider in self._context_providers:
			try:
				ctx = provider()
				if ctx:
					context_parts.append(ctx)
			except Exception as e:
				print(f"[conversation] Context provider error: {e}")

		messages = []

		# Inject perception/module context as a system message
		# right before the conversation so the LLM has fresh info
		if context_parts:
			context_block = "\n".join(context_parts)
			messages.append({
				"role": "system",
				"content": f"[Current context]\n{context_block}"
			})

		messages.extend(self.messages)
		return messages

	def clear(self):
		"""Reset conversation history."""
		self.messages.clear()

	def _trim(self):
		"""Keep history within the configured limit."""
		if self.trim_strategy == "sliding_window":
			if len(self.messages) > self.max_history:
				# Keep the most recent messages
				overflow = len(self.messages) - self.max_history
				self.messages = self.messages[overflow:]