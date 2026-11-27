import httpx
import json
import re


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
        client: httpx.AsyncClient | None = None
    ):
        self.role_name = role_name
        self.system_prompt = system_prompt
        self.model_name = model_name
        self.ollama_url = ollama_url
        self._shared_client = client

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> dict:
        """Sends a prompt to Ollama and returns the parsed JSON response."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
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
