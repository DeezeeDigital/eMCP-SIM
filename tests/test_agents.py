import json
import httpx
import pytest
from pathlib import Path
from agents.base_agent import BaseAgent, clean_json_string
from agents.test_agent import TestAgent


def test_clean_json_string():
    raw_with_markdown = "```json\n{\"status\": \"ok\"}\n```"
    assert clean_json_string(raw_with_markdown) == "{\"status\": \"ok\"}"

    raw_plain = "  {\"key\": 123}  "
    assert clean_json_string(raw_plain) == "{\"key\": 123}"

    raw_with_generic_codeblock = "```\n{\"result\": true}\n```"
    assert clean_json_string(raw_with_generic_codeblock) == "{\"result\": true}"


def test_test_agent_inheritance_and_defaults():
    agent = TestAgent()
    assert isinstance(agent, BaseAgent)
    assert agent.role_name == "TestAgent"
    assert agent.model_name == "gemma4:26b"
    assert agent.ollama_url == "http://localhost:11434/api/chat"
    assert agent.system_prompt == TestAgent.DEFAULT_SYSTEM_PROMPT
    assert agent.log_file is not None


def test_test_agent_custom_initialization(tmp_path):
    custom_prompt = "Custom system prompt for testing."
    custom_log = tmp_path / "custom.log"
    agent = TestAgent(
        role_name="CustomTester",
        system_prompt=custom_prompt,
        model_name="test-model",
        ollama_url="http://mock-host:11434/api/chat",
        log_file=custom_log,
    )
    assert agent.role_name == "CustomTester"
    assert agent.system_prompt == custom_prompt
    assert agent.model_name == "test-model"
    assert agent.ollama_url == "http://mock-host:11434/api/chat"
    assert agent.log_file == custom_log


@pytest.mark.asyncio
async def test_test_agent_ping_mocked():
    received_requests = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        received_requests.append(data)
        response_payload = {
            "message": {
                "role": "assistant",
                "content": json.dumps({"status": "ok", "agent": "TestAgent", "model": "gemma4:26b"})
            }
        }
        return httpx.Response(200, json=response_payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=None)
        result = await agent.ping()

    assert len(received_requests) == 1
    req = received_requests[0]
    assert req["model"] == "gemma4:26b"
    assert req["format"] == "json"
    assert req["messages"][0]["role"] == "system"
    assert req["messages"][0]["content"] == TestAgent.DEFAULT_SYSTEM_PROMPT
    assert "connectivity self-test" in req["messages"][1]["content"]

    assert result == {"status": "ok", "agent": "TestAgent", "model": "gemma4:26b"}


@pytest.mark.asyncio
async def test_test_agent_run_diagnostic_mocked():
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        content = "```json\n" + json.dumps({
            "status": "passed",
            "test_name": "db_connectivity",
            "observations": "All endpoints reachable",
            "metrics": {"latency_ms": 12.5}
        }) + "\n```"
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=None)
        result = await agent.run_diagnostic(
            test_name="db_connectivity",
            payload={"host": "localhost", "port": 5432}
        )

    assert result["status"] == "passed"
    assert result["test_name"] == "db_connectivity"
    assert result["metrics"]["latency_ms"] == 12.5


@pytest.mark.asyncio
async def test_test_agent_execute_task_plain_text():
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello world!"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=None)
        result = await agent.execute_task("Say hello", enforce_json=False)

    assert result == {"text": "Hello world!"}


@pytest.mark.asyncio
async def test_test_agent_json_decode_error_handling():
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        # Invalid JSON returned by assistant
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "NOT_JSON"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=None)
        result = await agent.execute_task("Format test", enforce_json=True)

    assert "error" in result
    assert "JSONDecodeError" in result["error"]
    assert result["raw_content"] == "NOT_JSON"


@pytest.mark.asyncio
async def test_test_agent_http_error_handling():
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content="Internal Server Error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=None)
        result = await agent.ping()

    assert "error" in result
    assert "500" in result["error"]


@pytest.mark.asyncio
async def test_test_agent_saves_prompt_and_output_to_file(tmp_path):
    log_file = tmp_path / "test_interactions.txt"

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        payload = {"status": "ok", "message": "Interaction saved"}
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(payload)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        agent = TestAgent(client=client, log_file=log_file)
        await agent.execute_task("Write a test log entry")

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "TIMESTAMP:" in content
    assert "AGENT ROLE:      TestAgent" in content
    assert "USER PROMPT:" in content
    assert "Write a test log entry" in content
    assert "OUTPUT / RESPONSE:" in content
    assert "Interaction saved" in content
