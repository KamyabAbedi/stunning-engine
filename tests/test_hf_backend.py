from pathlib import Path

from presup_maptask.hf_backend import chat_messages, max_new_tokens
from presup_maptask.runner import Task


def test_chat_messages_put_the_map_first() -> None:
    task = Task(key="k", kind="reply", text="hello", image=Path("maps/map12f.png"))
    [message] = chat_messages(task)
    assert message["role"] == "user"
    assert message["content"] == [
        {"type": "image", "path": "maps/map12f.png"},
        {"type": "text", "text": "hello"},
    ]


def test_token_limits_match_the_server_settings() -> None:
    assert max_new_tokens("probe") == 1
    assert max_new_tokens("reply") == 100
