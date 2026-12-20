from agentproof.ai.prompts import (
    SYSTEM_PROMPT,
    build_chat_messages,
)


def test_build_chat_messages():
    customer_message = "I cannot log into my account."

    messages = build_chat_messages(customer_message)

    assert len(messages) == 2

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT

    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == customer_message