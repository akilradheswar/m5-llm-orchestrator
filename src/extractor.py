import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ExtractionResult(BaseModel):
    """Strict output schema for the LLM."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[
        "sales",
        "support",
        "lead_qualification",
        "other"
    ]

    status: Literal[
        "success",
        "needs_review",
        "rejected"
    ]

    confidence: float = Field(
        ge=0.0,
        le=1.0
    )

    summary: str = Field(
        min_length=1,
        max_length=500
    )

    category: Literal[
        "lead",
        "customer_support",
        "general",
        "unknown"
    ]


def extract_structured_output(
    llm_response: str
) -> ExtractionResult:
    """
    Convert an LLM JSON response into validated data.
    Invalid responses raise a Pydantic ValidationError
    or ValueError.
    """

    try:
        data = json.loads(llm_response)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"LLM returned invalid JSON: {error}"
        ) from error

    return ExtractionResult.model_validate(data)


def validate_with_repair(
    initial_response: str,
    repair_callback=None
) -> ExtractionResult:
    """
    Validate once and allow exactly one repair attempt.
    """

    try:
        return extract_structured_output(initial_response)

    except (ValidationError, ValueError) as first_error:

        if repair_callback is None:
            raise

        repaired_response = repair_callback(
            initial_response,
            str(first_error)
        )

        # One bounded repair attempt only
        return extract_structured_output(repaired_response)