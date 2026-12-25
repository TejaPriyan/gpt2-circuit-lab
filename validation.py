import math

MAX_SENTENCE_LEN = 512
MIN_STEER_SCALE = -5.0
MAX_STEER_SCALE = 5.0


def validate_sentence(raw) -> tuple[str | None, str | None]:
    """Validate and sanitize a user sentence for GPT-2 circuit analysis."""
    if not isinstance(raw, str):
        return None, "Sentence must be a text string."
    cleaned = raw.strip()
    if not cleaned:
        return None, "Please provide a non-empty sentence."
    if len(cleaned) > MAX_SENTENCE_LEN:
        return None, f"Sentence exceeds maximum length of {MAX_SENTENCE_LEN} characters."
    return cleaned, None


def validate_steering_scale(raw, default: float = 1.0) -> tuple[float | None, str | None]:
    """Validate and clamp an attention head steering multiplier."""
    if raw is None:
        return default, None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, "Steering scale must be a finite number."
    if not math.isfinite(val):
        return None, "Steering scale must be a finite number."
    return max(MIN_STEER_SCALE, min(MAX_STEER_SCALE, val)), None
