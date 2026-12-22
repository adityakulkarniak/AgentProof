from contextvars import ContextVar


_request_id: ContextVar[str] = ContextVar(
    "agentproof_request_id",
    default="background",
)


def set_request_id(request_id: str):
    return _request_id.set(request_id)


def reset_request_id(token) -> None:
    _request_id.reset(token)


def get_request_id() -> str:
    return _request_id.get()