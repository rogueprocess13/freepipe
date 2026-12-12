"""Error classes and exceptions shared by all freepipe modules."""
from __future__ import annotations

import enum
from typing import List, Optional


class ErrorClass(str, enum.Enum):
    """Every way a model call can fail, as seen by the caller."""

    RATE_LIMIT = "rate_limit"            # 429 from OpenRouter itself (20/min)
    UPSTREAM_429 = "upstream_429"        # 429 from the provider behind the model
    DAILY_LIMIT = "daily_limit"          # daily free-request cap reached
    NEGATIVE_BALANCE = "negative_balance"  # 402
    AUTH = "auth"                        # 401 / 403
    MODEL_GONE = "model_gone"            # 404, retired model id
    SERVER = "server"                    # 5xx
    TIMEOUT = "timeout"                  # hard per-request timeout
    EMPTY = "empty"                      # 200 but no content and no tool calls
    TRUNCATED = "truncated"              # finish_reason == "length"
    BODY_ERROR = "body_error"            # 200 with an `error` object / finish_reason "error"
    BAD_JSON = "bad_json"                # response body is not JSON
    TEXT_TOOL_CALL = "text_tool_call"    # pseudo tool call written as text
    NETWORK = "network"                  # DNS, connection reset, TLS ...


E = ErrorClass

#: Failures where trying again (after a pause) can help.
RETRYABLE = frozenset({E.RATE_LIMIT, E.UPSTREAM_429, E.SERVER, E.TIMEOUT, E.EMPTY,
                       E.TRUNCATED, E.BODY_ERROR, E.BAD_JSON, E.TEXT_TOOL_CALL, E.NETWORK})
#: Failures that no retry or fallback model can fix; the run must stop.
FATAL = frozenset({E.DAILY_LIMIT, E.NEGATIVE_BALANCE, E.AUTH})
#: Failures that mean "this model id is dead": move on at once.
SWITCH_MODEL = frozenset({E.MODEL_GONE})
#: Failures blamed on the model (count toward quarantine). Rate limits,
#: truncation, auth and our own network problems are not the model's fault.
MODEL_FAULT = frozenset({E.MODEL_GONE, E.UPSTREAM_429, E.SERVER, E.TIMEOUT, E.EMPTY, E.BODY_ERROR})
#: Failures where the request never reached a model (do not charge the daily budget).
NOT_COUNTED = frozenset({E.RATE_LIMIT, E.UPSTREAM_429, E.AUTH, E.NEGATIVE_BALANCE,
                         E.NETWORK, E.MODEL_GONE})


class FreepipeError(Exception):
    """Base class for all freepipe exceptions."""


class FatalError(FreepipeError):
    """A failure that must stop the whole run (auth, billing, missing key)."""

    def __init__(self, message: str, error_class: Optional[ErrorClass] = None):
        super().__init__(message)
        self.error_class = error_class


class BudgetExhausted(FatalError):
    """The daily free-request budget (minus the reserve margin) is used up."""


class DeadlineExceeded(FreepipeError):
    """The global deadline passed. Progress is saved; resume later."""


class StepFailed(FreepipeError):
    """The retry ladder gave up and no default value was supplied."""

    def __init__(self, message: str, attempts: Optional[List["object"]] = None):
        super().__init__(message)
        self.attempts = attempts or []
