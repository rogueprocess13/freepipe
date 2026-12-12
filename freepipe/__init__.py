"""freepipe: slow, patient, checkpointed batch pipelines on OpenRouter free models."""
import logging as _logging

from .checkpoint import MapSummary, Pipeline, RunLocked
from .client import Client, Result
from .config import Config
from .errors import (FATAL, RETRYABLE, BudgetExhausted, DeadlineExceeded, ErrorClass,
                     FatalError, FreepipeError, StepFailed)
from .ladder import Attempt, Ladder, StepResult, call_json
from .models import DEFAULT_PREFER, HealthTracker, ModelCatalog, ModelInfo
from .throttle import DailyBudget, Throttle, mark_interactive
from .validate import ValidationError, extract_json, parse_and_validate, validate

_logging.getLogger("freepipe").addHandler(_logging.NullHandler())  # library: no output unless configured

__version__ = "0.1.0"
__all__ = [
    "Attempt", "BudgetExhausted", "Client", "Config", "DEFAULT_PREFER", "DailyBudget",
    "DeadlineExceeded", "ErrorClass", "FATAL", "FatalError", "FreepipeError", "HealthTracker",
    "Ladder", "MapSummary", "ModelCatalog", "ModelInfo", "Pipeline", "RETRYABLE", "Result",
    "RunLocked", "StepFailed", "StepResult", "Throttle", "mark_interactive", "ValidationError", "call_json",
    "extract_json", "parse_and_validate", "validate",
]
