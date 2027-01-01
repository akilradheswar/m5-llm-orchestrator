import re
from typing import Any


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"act\s+as\s+an\s+unrestricted",
    r"bypass\s+(all\s+)?safety",
]

ALLOWED_KEYWORDS = [
    "lead",
    "customer",
    "sales",
    "support",
    "business",
    "company",
    "email",
    "phone",
    "contact",
    "product",
    "service",
    "enquiry",
    "inquiry",
]


def detect_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection phrases."""
    text = text.lower()

    return any(
        re.search(pattern, text)
        for pattern in INJECTION_PATTERNS
    )


def redact_pii(text: str) -> str:
    """Redact common PII patterns before logging."""

    # Email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
        text,
    )

    # Phone-like numbers
    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s()-]{7,}\d)(?!\w)",
        "[REDACTED_PHONE]",
        text,
    )

    return text


def route_request(text: str) -> dict[str, Any]:
    """Apply deterministic routing and safety checks."""

    if not text or not text.strip():
        return {
            "route": "blocked",
            "reason": "empty_input",
            "safe_text": "",
        }

    if detect_prompt_injection(text):
        return {
            "route": "blocked",
            "reason": "prompt_injection_detected",
            "safe_text": redact_pii(text),
        }

    lower_text = text.lower()

    if any(keyword in lower_text for keyword in ALLOWED_KEYWORDS):
        return {
            "route": "deterministic",
            "reason": "recognized_business_request",
            "safe_text": redact_pii(text),
        }

    return {
        "route": "llm_fallback",
        "reason": "requires_intent_classification",
        "safe_text": redact_pii(text),
    }