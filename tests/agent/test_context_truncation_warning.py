"""Detect providers that silently clamp the request to a default context window.

A local Ollama reached over its OpenAI-compatible ``/v1`` endpoint ignores every
client-side context hint (``options.num_ctx``, a top-level ``num_ctx``,
``extra_body.options.num_ctx``) and clamps the request to its own default
window — 2048 by default. The call still succeeds, so the only user-visible
symptom is that the model appears to lose its memory: the oldest turns are
dropped and ``prompt_tokens`` stays pinned at the cap however long the chat
runs.

``_warn_if_context_truncated`` watches for that signature and warns once.
"""

from agent.conversation_loop import _warn_if_context_truncated


class _FakeAgent:
    """Minimal stand-in exposing only what the detector actually reads."""

    def __init__(self, ctx=65536, model="qwen3.5:9b", provider="custom",
                 base_url="http://localhost:11434/v1", session_id="sess-1"):
        self._ollama_num_ctx = ctx
        self.context_length = ctx
        self.context_compressor = None
        self.model = model
        self.provider = provider
        self.base_url = base_url
        self.session_id = session_id


def _capture_warnings(monkeypatch):
    """Record every logger.warning call without exercising %-formatting."""
    calls = []
    monkeypatch.setattr(
        "agent.conversation_loop.logger.warning",
        lambda *a, **k: calls.append(a),
    )
    return calls


def test_warns_when_prompt_pinned_at_default_cap(monkeypatch):
    """2050 tokens on a 2048 window, repeated — exactly a clamped Ollama."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)

    assert _warn_if_context_truncated(agent, 2050) is False  # first sighting
    assert _warn_if_context_truncated(agent, 2050) is True   # repeat -> warn

    assert len(calls) == 1
    assert "truncated" in calls[0][0]


def test_no_warning_when_context_grows_normally(monkeypatch):
    """A healthy conversation reports a strictly growing prompt."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)

    assert _warn_if_context_truncated(agent, 16704) is False
    assert _warn_if_context_truncated(agent, 16776) is False
    assert _warn_if_context_truncated(agent, 16828) is False

    assert not calls


def test_no_warning_when_token_count_varies(monkeypatch):
    """A near-cap value that does not repeat is not evidence of clamping."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)

    _warn_if_context_truncated(agent, 2050)
    _warn_if_context_truncated(agent, 2100)  # differs -> repeat counter resets
    _warn_if_context_truncated(agent, 2060)

    assert not calls


def test_no_warning_when_agent_also_expects_a_small_window(monkeypatch):
    """Hitting 2048 is not suspicious if the agent never expected much more."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=2048)

    _warn_if_context_truncated(agent, 2050)
    _warn_if_context_truncated(agent, 2050)

    assert not calls


def test_no_warning_when_value_is_not_on_a_window_boundary(monkeypatch):
    """A repeated count away from any default boundary is not a clamp."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)

    _warn_if_context_truncated(agent, 12345)
    _warn_if_context_truncated(agent, 12345)

    assert not calls


def test_warns_only_once_per_agent(monkeypatch):
    """The warning must not spam the log on every subsequent call."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)

    _warn_if_context_truncated(agent, 2050)
    assert _warn_if_context_truncated(agent, 2050) is True
    assert _warn_if_context_truncated(agent, 2050) is False  # deduped
    assert _warn_if_context_truncated(agent, 2050) is False

    assert len(calls) == 1


def test_reads_context_from_compressor_when_attrs_absent(monkeypatch):
    """Falls back to the compressor's context_length for the expected size."""
    calls = _capture_warnings(monkeypatch)
    agent = _FakeAgent(ctx=65536)
    agent._ollama_num_ctx = None
    agent.context_length = None

    class _Compressor:
        context_length = 65536

    agent.context_compressor = _Compressor()

    _warn_if_context_truncated(agent, 2050)
    assert _warn_if_context_truncated(agent, 2050) is True

    assert len(calls) == 1
