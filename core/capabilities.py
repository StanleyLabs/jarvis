from __future__ import annotations

"""Capability context to prevent perception hallucinations."""


class CapabilityContext:
	"""Builds strict capability/perception instructions for each turn."""

	def __init__(self, modules: dict, agent_config: dict | None = None):
		self.camera_enabled = bool(modules.get("camera", False))
		self.voice_enabled = bool(modules.get("voice", False))
		self.text_enabled = bool(modules.get("text_cli", True))
		tools_cfg = (agent_config or {}).get("tools", {})
		self.tools_enabled = bool(tools_cfg.get("enabled", True))
		self.web_search_enabled = bool(tools_cfg.get("web_search", True))

	def build_system_context(self) -> str:
		camera_status = "ON" if self.camera_enabled else "OFF"
		voice_status = "ON" if self.voice_enabled else "OFF"
		text_status = "ON" if self.text_enabled else "OFF"
		web_status = "ON" if (self.tools_enabled and self.web_search_enabled) else "OFF"

		return (
			"[Capability Guardrails]\n"
			f"- Camera vision: {camera_status}\n"
			f"- Voice interface: {voice_status}\n"
			f"- Text interface: {text_status}\n"
			f"- Web search: {web_status}\n"
			"Never claim to see, watch, observe, or detect anything visually unless a "
			"`Camera observation:` line is present in the current turn context.\n"
			"If camera is OFF, explicitly state that vision is unavailable when asked "
			"about visual details.\n"
			"If web search is ON, do not claim you lack internet access or current information.\n"
			"If a capability is unavailable, say so directly instead of guessing."
		)
