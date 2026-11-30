"""ClaudeLLM against a fake Anthropic SDK client: checks the exact request we send."""

from types import SimpleNamespace

import pytest

from scholarrag.llm import FALLBACK_BETA, ClaudeLLM, LLMConfigError, LLMSettings, ResponseCache


class FakeStream:
    def __init__(self, text, stop_reason="end_turn"):
        self._text, self._stop = text, stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def text_stream(self):
        yield from (self._text[i:i + 4] for i in range(0, len(self._text), 4))

    def get_final_message(self):
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self._text)],
            stop_reason=self._stop, model="fake-model",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5), _request_id="req_1")


class FakeMessages:
    def __init__(self, text="hello", stop_reason="end_turn"):
        self.calls = []
        self.text, self.stop = text, stop_reason

    def stream(self, **params):
        self.calls.append(params)
        return FakeStream(self.text, self.stop)


def fake_client(**kw):
    msgs, beta_msgs = FakeMessages(**kw), FakeMessages(**kw)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=beta_msgs)), msgs, beta_msgs


def test_settings_from_env(monkeypatch):
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)
    with pytest.raises(LLMConfigError, match="CLAUDE_MODEL"):
        LLMSettings.from_env()
    monkeypatch.setenv("CLAUDE_MODEL", "claude-opus-5-5")
    s = LLMSettings.from_env()
    assert s.model == "claude-opus-5-5" and s.fallbacks
    monkeypatch.setenv("CLAUDE_FALLBACKS", "off")
    assert not LLMSettings.from_env().fallbacks
    monkeypatch.setenv("CLAUDE_JUDGE_MODEL", "claude-sonnet-5-5")
    assert LLMSettings.from_env("judge").model == "claude-sonnet-5-5"
    monkeypatch.setenv("CLAUDE_MODEL", "some-other-model")
    monkeypatch.delenv("CLAUDE_FALLBACKS")
    assert not LLMSettings.from_env().fallbacks  # only for models that support it


def test_requires_api_key_when_no_client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        ClaudeLLM(LLMSettings(model="m"))


def test_request_shape_plain():
    client, msgs, beta = fake_client(text='{"a": 1}')
    llm = ClaudeLLM(LLMSettings(model="m", effort="low"), client=client)
    res = llm.complete("sys", "hi", json_schema={"type": "object"}, cache_system=True)
    p = msgs.calls[0]
    assert p["model"] == "m" and p["messages"] == [{"role": "user", "content": "hi"}]
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(p)
    assert beta.calls == []
    assert res.text == '{"a": 1}' and res.json() == {"a": 1}  # thinking block ignored
    assert res.usage["input_tokens"] == 10 and res.request_id == "req_1"


def test_fallbacks_use_beta_endpoint():
    client, msgs, beta = fake_client()
    ClaudeLLM(LLMSettings(model="claude-opus-5-5", fallbacks=True), client=client).complete("s", "u")
    assert msgs.calls == []
    assert beta.calls[0]["betas"] == [FALLBACK_BETA] and beta.calls[0]["fallbacks"] == "default"


def test_cache_hits_and_skips_refusals(tmp_path):
    client, msgs, _ = fake_client(text="answer")
    llm = ClaudeLLM(LLMSettings(model="m"), client=client, cache=ResponseCache(tmp_path))
    assert not llm.complete("s", "u").from_cache
    assert llm.complete("s", "u").from_cache
    assert len(msgs.calls) == 1
    llm.complete("s", "different")
    assert len(msgs.calls) == 2

    client2, msgs2, _ = fake_client(text="", stop_reason="refusal")
    llm2 = ClaudeLLM(LLMSettings(model="m"), client=client2, cache=ResponseCache(tmp_path / "r"))
    assert llm2.complete("s", "u").refused
    llm2.complete("s", "u")
    assert len(msgs2.calls) == 2  # refusal not cached


def test_stream_text_yields_deltas_then_result():
    client, _, _ = fake_client(text="hello world")
    items = list(ClaudeLLM(LLMSettings(model="m"), client=client).stream_text("s", "u"))
    assert "".join(i for i in items[:-1]) == "hello world"
    assert items[-1].text == "hello world" and items[-1].stop_reason == "end_turn"
