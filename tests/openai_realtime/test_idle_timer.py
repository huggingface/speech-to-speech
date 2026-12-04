"""Unit tests for the server-VAD idle timer.

Backs `turn_detection.idle_timeout_ms`: after a model response finishes and the
caller stays silent for the configured period, the server prompts them. Pure
clock arithmetic here - the router owns the I/O.
"""

import pytest

from speech_to_speech.api.openai_realtime.idle_timer import IdleTimer


class TestIdleTimer:
    def test_starts_disarmed(self):
        assert IdleTimer().expired_at(100.0) is False

    def test_does_not_fire_before_the_timeout(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.4) is False

    def test_fires_once_the_timeout_elapses(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.5) is True

    def test_fires_only_once_per_arming(self):
        """The router polls in a loop; a second poll must not re-fire."""
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.6) is True
        assert t.expired_at(10.7) is False

    def test_disarm_prevents_firing(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        t.disarm()
        assert t.expired_at(99.0) is False

    def test_rearming_restarts_the_clock(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        t.arm(now=10.4, timeout_ms=500)
        assert t.expired_at(10.6) is False
        assert t.expired_at(10.9) is True

    def test_arm_with_none_timeout_stays_disarmed(self):
        """idle_timeout_ms is unset for most sessions; that must be a no-op."""
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=None)
        assert t.expired_at(9999.0) is False

    def test_arm_with_non_positive_timeout_stays_disarmed(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=0)
        assert t.expired_at(9999.0) is False

    def test_silent_span_ms_reports_the_measured_gap(self):
        """The protocol event carries the silent segment it observed."""
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.silent_span_ms(10.75) == 750

    def test_silent_span_survives_firing(self):
        """Callers fire first, then build the event - the span must still be
        readable at that point, not reset by the firing itself.
        """
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.75) is True
        assert t.silent_span_ms(10.75) == 750


class TestInputBufferPosition:
    """input_audio_buffer.timeout_triggered reports offsets from the start of
    audio written to the input buffer, so that position has to accumulate
    across the whole session rather than reset per utterance.
    """

    def test_append_advances_buffer_position(self, service, conn_id):
        from speech_to_speech.api.openai_realtime.service import PIPELINE_SAMPLE_RATE

        st = service._state(conn_id)
        assert st.input_buffer_ms == 0
        one_second = b"\x00" * (PIPELINE_SAMPLE_RATE * 2)
        service.audio.append_pcm(conn_id, one_second, PIPELINE_SAMPLE_RATE)
        assert st.input_buffer_ms == pytest.approx(1000, abs=40)

    def test_position_accumulates_across_utterances(self, service, conn_id):
        from speech_to_speech.api.openai_realtime.service import PIPELINE_SAMPLE_RATE

        st = service._state(conn_id)
        half = b"\x00" * (PIPELINE_SAMPLE_RATE)
        service.audio.append_pcm(conn_id, half, PIPELINE_SAMPLE_RATE)
        service.audio.append_pcm(conn_id, half, PIPELINE_SAMPLE_RATE)
        assert st.input_buffer_ms == pytest.approx(1000, abs=40)


class TestIdleResponseInstructions:
    """The idle prompt has to steer the model without discarding the session
    persona: per-response instructions replace the session ones rather than
    adding to them, so they are combined here.
    """

    def test_nudge_alone_when_session_has_no_instructions(self):
        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_instructions

        out = idle_response_instructions(None)
        assert "silent" in out.lower() or "quiet" in out.lower()
        assert "repeat" in out.lower()

    def test_keeps_session_instructions_and_appends_the_nudge(self):
        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_instructions

        out = idle_response_instructions("You are an 8x8 support agent. Be brief.")
        assert out.startswith("You are an 8x8 support agent. Be brief.")
        assert "repeat" in out.lower()

    def test_blank_session_instructions_treated_as_absent(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_instructions

        # Same seed on both sides: the template draw is random, the handling of
        # blank instructions is what is under test.
        assert idle_response_instructions("   ", rng=random.Random(3)) == idle_response_instructions(
            None, rng=random.Random(3)
        )


class TestIdleTemplates:
    """Varying the check-in is left to a template pool rather than to the
    model: asking a small model to "vary the wording" across turns tends to
    produce the same line every time.
    """

    def test_every_template_uses_ellipsis_pauses(self):
        from speech_to_speech.api.openai_realtime.idle_timer import IDLE_TEMPLATES

        assert IDLE_TEMPLATES
        assert all("..." in t for t in IDLE_TEMPLATES)

    def test_instructions_carry_one_of_the_templates(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import (
            IDLE_TEMPLATES,
            idle_response_instructions,
        )

        out = idle_response_instructions(None, rng=random.Random(0))
        assert sum(t in out for t in IDLE_TEMPLATES) == 1

    def test_different_draws_select_different_templates(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_instructions

        rng = random.Random(1234)
        seen = {idle_response_instructions(None, rng=rng) for _ in range(40)}
        assert len(seen) > 1

    def test_template_is_carried_alongside_the_session_persona(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import (
            IDLE_TEMPLATES,
            idle_response_instructions,
        )

        out = idle_response_instructions("You are an 8x8 support agent.", rng=random.Random(7))
        assert out.startswith("You are an 8x8 support agent.")
        assert sum(t in out for t in IDLE_TEMPLATES) == 1


class TestConfigurableTemplates:
    """Deployments word their check-in differently (brand voice, language), so
    the pool is overridable from the CLI.
    """

    def test_custom_templates_replace_the_defaults(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import (
            IDLE_TEMPLATES,
            idle_response_instructions,
        )

        custom = ("Ahem... anyone home?", "Well... shall I carry on?")
        out = idle_response_instructions(None, templates=custom, rng=random.Random(0))
        assert sum(t in out for t in custom) == 1
        assert not any(t in out for t in IDLE_TEMPLATES)

    def test_empty_template_pool_falls_back_to_the_defaults(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import (
            IDLE_TEMPLATES,
            idle_response_instructions,
        )

        out = idle_response_instructions(None, templates=(), rng=random.Random(0))
        assert sum(t in out for t in IDLE_TEMPLATES) == 1


class TestResponseActiveExclusion:
    """The idle window measures how long the *caller* has been silent, so time
    spent with a response in flight must not count towards it: the model
    holding the floor is not the caller going quiet.
    """

    def test_does_not_fire_while_a_response_is_active(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.6, response_active=True) is False

    def test_deadline_is_held_not_consumed_while_active(self):
        """Holding must not burn the one shot - otherwise a response spanning
        the deadline would swallow the timeout entirely.
        """
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(10.6, response_active=True) is False
        assert t.expired_at(10.7, response_active=False) is True

    def test_rearming_after_the_response_restarts_the_window(self):
        """The response-complete path re-arms, so the caller gets a full idle
        window measured from the end of the response rather than a deadline
        that expired while the model was still speaking.
        """
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        assert t.expired_at(12.0, response_active=True) is False
        t.arm(now=12.0, timeout_ms=500)  # response complete
        assert t.expired_at(12.3) is False
        assert t.expired_at(12.5) is True

    def test_silent_span_measures_from_the_response_end(self):
        t = IdleTimer()
        t.arm(now=10.0, timeout_ms=500)
        t.arm(now=12.0, timeout_ms=500)
        assert t.expired_at(12.5) is True
        assert t.silent_span_ms(12.5) == 500


class TestIdleResponseParams:
    """A check-in must not be able to act on the caller's behalf. Left with the
    session tools, the model answers its own pending question - observed live
    as the idle prompt calling transferCall after the agent had asked "shall I
    transfer you to sales?", which both ended the call and produced a turn with
    no text, hence no audio.
    """

    def test_suppresses_tools_for_the_check_in(self):
        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_params

        assert idle_response_params(None).tool_choice == "none"

    def test_uses_tool_choice_rather_than_an_empty_tool_list(self):
        """An empty list is falsy, and the LLM layer resolves tools with
        `response.tools if response and response.tools else session.tools`, so
        tools=[] silently falls back to the session tools.
        """
        from speech_to_speech.api.openai_realtime.idle_timer import idle_response_params

        params = idle_response_params(None)
        assert not params.tools, "tools must stay unset; suppression rides on tool_choice"

    def test_carries_the_check_in_instructions(self):
        import random

        from speech_to_speech.api.openai_realtime.idle_timer import (
            IDLE_TEMPLATES,
            idle_response_params,
        )

        params = idle_response_params("You are an 8x8 agent.", rng=random.Random(5))
        assert params.instructions is not None
        assert params.instructions.startswith("You are an 8x8 agent.")
        assert sum(t in params.instructions for t in IDLE_TEMPLATES) == 1
