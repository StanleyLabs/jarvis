from __future__ import annotations

"""
Brain module — wraps the LLM backend.

Currently uses Ollama. Designed so you can swap the backend
(llama-cpp-python, TensorRT-LLM, etc.) by changing this one file.
"""

import ollama


class Brain:
	def __init__(self, config: dict):
		self.model = config.get("model", "llama3.2:3b")
		self.host = config.get("host", "http://localhost:11434")
		self.system_prompt = config.get("system_prompt", "You are a helpful assistant.")
		self.temperature = config.get("temperature", 0.7)
		self.max_tokens = config.get("max_tokens", 0)

		# Initialize the Ollama client pointing at the configured host
		self.client = ollama.Client(host=self.host)

		# Verify connection and model availability
		self._verify()

	def _verify(self):
		"""Check that Ollama is running and the model is available."""
		try:
			models = self.client.list()
			available = [m.model for m in models.models]
			# Ollama sometimes appends ":latest" — check with and without
			model_found = any(
				self.model in name or name.startswith(self.model)
				for name in available
			)
			if not model_found:
				print(f"[brain] Warning: model '{self.model}' not found locally.")
				print(f"[brain] Available models: {available}")
				print(f"[brain] Run: ollama pull {self.model}")
		except Exception as e:
			print(f"[brain] Could not connect to Ollama at {self.host}")
			print(f"[brain] Error: {e}")
			print(f"[brain] Make sure Ollama is running: ollama serve")
			raise

	def chat(self, messages: list[dict]) -> str:
		"""
		Send a conversation to the LLM and get a response.

		Args:
			messages: List of {"role": "user"|"assistant", "content": "..."}
					  The system prompt is prepended automatically.

		Returns:
			The assistant's response text.
		"""
		# Build the full message list with system prompt
		full_messages = [
			{"role": "system", "content": self.system_prompt}
		] + messages

		# Build options
		options = {"temperature": self.temperature}
		if self.max_tokens > 0:
			options["num_predict"] = self.max_tokens

		response = self.client.chat(
			model=self.model,
			messages=full_messages,
			options=options,
		)

		return response.message.content

	def chat_stream(self, messages: list[dict]):
		"""
		Stream a response token by token (generator).

		Yields:
			String chunks as they arrive.
		"""
		full_messages = [
			{"role": "system", "content": self.system_prompt}
		] + messages

		options = {"temperature": self.temperature}
		if self.max_tokens > 0:
			options["num_predict"] = self.max_tokens

		stream = self.client.chat(
			model=self.model,
			messages=full_messages,
			options=options,
			stream=True,
		)

		for chunk in stream:
			if chunk.message.content:
				yield chunk.message.content