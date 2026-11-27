from .base_agent import BaseAgent, clean_json_string

__all__ = ["BaseAgent", "clean_json_string", "TestAgent"]


def __getattr__(name: str):
    if name == "TestAgent":
        from .test_agent import TestAgent
        return TestAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
