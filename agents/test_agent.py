import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import httpx

try:
    from .base_agent import BaseAgent
except ImportError:
    from base_agent import BaseAgent

DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "test_agent_output.txt"


class TestAgent(BaseAgent):
    """
    TestAgent extends BaseAgent to provide testing, diagnostic,
    structured task execution capabilities, and automatic prompt/output logging to a text file.
    """

    # Tell pytest not to discover this class as a test suite
    __test__ = False

    DEFAULT_SYSTEM_PROMPT = (
        "You are a specialized diagnostic and test agent in the ExtendedMCPSIM system.\n"
        "Your role is to evaluate inputs, verify system behaviors, and perform self-tests.\n"
        "Unless instructed otherwise, you must always respond in valid JSON format with keys: "
        "'status' (e.g. 'success' | 'failed'), 'details', and 'output'."
    )

    def __init__(
        self,
        role_name: str = "TestAgent",
        system_prompt: Optional[str] = None,
        model_name: str = "gemma4:26b",
        ollama_url: str = "http://localhost:11434/api/chat",
        client: Optional[httpx.AsyncClient] = None,
        log_file: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
    ):
        super().__init__(
            role_name=role_name,
            system_prompt=system_prompt or self.DEFAULT_SYSTEM_PROMPT,
            model_name=model_name,
            ollama_url=ollama_url,
            client=client,
        )
        self.log_file = Path(log_file) if log_file else None

    async def generate_response(self, prompt: str, enforce_json: bool = True) -> Dict[str, Any]:
        """
        Sends a prompt to Ollama, parses the response, and logs prompt/output to a text file.
        """
        result = await super().generate_response(prompt=prompt, enforce_json=enforce_json)
        if self.log_file:
            self._save_interaction(prompt=prompt, result=result, enforce_json=enforce_json)
        return result

    def _save_interaction(self, prompt: str, result: Dict[str, Any], enforce_json: bool = True) -> None:
        """
        Appends the prompt, system prompt, metadata, and LLM output to the configured text file.
        """
        if not self.log_file:
            return
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = [
                "=" * 80,
                f"TIMESTAMP:       {timestamp}",
                f"AGENT ROLE:      {self.role_name}",
                f"MODEL:           {self.model_name}",
                f"OLLAMA URL:      {self.ollama_url}",
                f"JSON ENFORCED:   {enforce_json}",
                "-" * 80,
                "SYSTEM PROMPT:",
                self.system_prompt.strip(),
                "-" * 80,
                "USER PROMPT:",
                prompt.strip(),
                "-" * 80,
                "OUTPUT / RESPONSE:",
                json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result),
                "=" * 80,
                "\n",
            ]
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write("\n".join(entry))
        except Exception as e:
            print(f"[{self.role_name}] Failed to save prompt/output to {self.log_file}: {e}")

    async def ping(self) -> Dict[str, Any]:
        """
        Sends a lightweight probe to test connectivity and responsiveness of the model.
        """
        prompt = (
            "Perform a connectivity self-test. Return a JSON object with: "
            '{"status": "ok", "agent": "' + self.role_name + '\", "model": "' + self.model_name + '"}'
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)

    async def run_diagnostic(self, test_name: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Runs a diagnostic check with structured input and expects a validated diagnostic report.
        """
        payload_str = json.dumps(payload or {})
        prompt = (
            f"Run diagnostic check '{test_name}'.\n"
            f"Input Payload: {payload_str}\n"
            "Analyze the payload and return a JSON object with:\n"
            "- status: 'passed' or 'failed'\n"
            "- test_name: name of the test\n"
            "- observations: brief summary of findings\n"
            "- metrics: any numeric or status metrics evaluated"
        )
        return await self.generate_response(prompt=prompt, enforce_json=True)

    async def execute_task(self, task_description: str, enforce_json: bool = True) -> Dict[str, Any]:
        """
        Executes a generalized test task and formats the result.
        """
        prompt = f"Execute the following task:\n{task_description}"
        return await self.generate_response(prompt=prompt, enforce_json=enforce_json)


async def _main():
    print(f"--- Initializing {TestAgent.__name__} ---")
    agent = TestAgent()
    print(f"Agent Role: {agent.role_name}")
    print(f"Model Name: {agent.model_name}")
    print(f"Ollama URL: {agent.ollama_url}")
    print(f"Log Output File: {agent.log_file.resolve()}")

    print("\n--- 1. Testing with Mock httpx.AsyncClient (Offline Simulation) ---")

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        mock_reply = {
            "model": data.get("model"),
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "status": "ok",
                    "agent": "MockTestAgent",
                    "model": data.get("model"),
                    "details": "Mock transport test succeeded"
                })
            }
        }
        return httpx.Response(200, json=mock_reply)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    mock_agent = TestAgent(role_name="MockTestAgent", client=mock_client)

    ping_result = await mock_agent.ping()
    print(f"Mock Ping Result: {ping_result}")

    diagnostic_result = await mock_agent.run_diagnostic(
        test_name="connection_health",
        payload={"timeout": 30, "retries": 3}
    )
    print(f"Mock Diagnostic Result: {diagnostic_result}")

    await mock_client.aclose()

    print("\n--- 2. Live Ollama Test (attempting connection) ---")
    live_result = await agent.ping()
    print(f"Live Ping Result: {live_result}")

    print(f"\nAll prompts and outputs have been saved to: {agent.log_file.resolve()}")


if __name__ == "__main__":
    asyncio.run(_main())
