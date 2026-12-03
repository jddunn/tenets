from types import SimpleNamespace
from unittest.mock import Mock, patch

from tenets.core.summarizer.llm import LLMSummarizer, create_llm_summarizer


def test_summary_uses_haiku_with_low_effort():
    with patch.object(LLMSummarizer, "_initialize_client"):
        strategy = create_llm_summarizer(provider="anthropic", api_key="test-key")
    create = Mock(
        return_value=SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text="A short summary."),
            ],
        )
    )
    strategy.summarizer.client = SimpleNamespace(messages=SimpleNamespace(create=create))

    assert strategy.summarize("Some longer text to summarize.") == "A short summary."
    assert create.call_args.kwargs["model"] == "claude-haiku-5-5"
    assert create.call_args.kwargs["extra_body"] == {"output_config": {"effort": "low"}}
    assert "temperature" not in create.call_args.kwargs
