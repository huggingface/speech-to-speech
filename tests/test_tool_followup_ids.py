from speech_to_speech.api.openai_realtime.tool_followup import tool_call_ids


def test_valid_ids_are_parsed():
    assert tool_call_ids('["call_1", "call_2"]') == {"call_1", "call_2"}


def test_deeply_nested_metadata_is_rejected():
    assert tool_call_ids("[" * 3000 + "]" * 3000) == set()
