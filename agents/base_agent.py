import httpx
import json
import re
from typing import Any, Dict, Optional


def clean_json_string(raw_str: str) -> str:
    """Strips markdown code blocks and trims whitespace from JSON strings."""
    text = raw_str.strip()
    if text.startswith("```"):
        # Remove opening ``` or ```json
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        # Remove trailing ```
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    return text


class BaseAgent:
    def __init__(
        self,
        role_name: str,
        system_prompt: str,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        temperature: float = 0.1,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        self.role_name = role_name
        self.system_prompt = system_prompt
        self.model_name = model_name
        self.ollama_url = ollama_url
        self._shared_client = client
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.seed = seed
        self.options: Dict[str, Any] = dict(options) if options else {}

    def set_sampling_options(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Updates default Ollama sampling parameters on this agent instance."""
        if temperature is not None:
            self.temperature = float(temperature)
        if top_p is not None:
            self.top_p = float(top_p)
        self.seed = seed

    def is_mocked_transport(self) -> bool:
        """Returns True if backed by an httpx.MockTransport (unit tests)."""
        return isinstance(getattr(self._shared_client, "_transport", None), httpx.MockTransport)

    async def generate_response(
        self,
        prompt: str,
        enforce_json: bool = True,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Sends a prompt to Ollama and returns the parsed JSON response."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]

        merged_options: Dict[str, Any] = {
            "temperature": self.temperature if temperature is None else float(temperature),
            "top_p": self.top_p,
        }
        effective_seed = self.seed if seed is None else seed
        if effective_seed is not None:
            merged_options["seed"] = int(effective_seed)
        if self.options:
            merged_options.update(self.options)
        if options:
            merged_options.update(options)

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": merged_options,
        }

        if enforce_json:
            payload["format"] = "json"

        try:
            if self._shared_client is not None and not self._shared_client.is_closed:
                response = await self._shared_client.post(self.ollama_url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(self.ollama_url, json=payload)

            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "").strip()

            if enforce_json:
                cleaned = clean_json_string(content)
                return json.loads(cleaned)
            return {"text": content}

        except json.JSONDecodeError as e:
            print(f"[{self.role_name}] JSON parse error: {e} | Raw output: {content}")
            return {"error": f"JSONDecodeError: {e}", "raw_content": content}
        except Exception as e:
            print(f"[{self.role_name}] Error: {e}")
            return {"error": str(e)}
