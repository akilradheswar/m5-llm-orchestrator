from collections import deque
from typing import Any

from src.router import route_request
from src.providers import generate_with_failover, ProviderError
from src.extractor import validate_with_repair


# Dead-letter queue for requests needing human review
manual_review_queue = deque()


def repair_response(original_response: str, error: str) -> str:
    """Ask an LLM to correct invalid JSON using validation feedback."""

    repair_prompt = f"""
Correct the following response into valid JSON.

Original response:
{original_response}

Validation errors:
{error}

Return ONLY JSON with these exact fields:
intent, status, confidence, summary, category.

Allowed intent:
sales, support, lead_qualification, other

Allowed status:
success, needs_review, rejected

Allowed category:
lead, customer_support, general, unknown
"""

    result = generate_with_failover(repair_prompt)
    return result["response"]


def process_request(
    user_text: str,
    provider_function=None,
    repair_function=None,
) -> dict[str, Any]:
    """
    Process a user request through routing, LLM extraction,
    provider failover, and one validation repair.
    """

    routing = route_request(user_text)

    if routing["route"] == "blocked":
        return {
            "status": "blocked",
            "reason": routing["reason"],
        }

    prompt = f"""
Analyze the following business request.

Return ONLY a JSON object with:
intent, status, confidence, summary, category.

Allowed intent:
sales, support, lead_qualification, other

Allowed status:
success, needs_review, rejected

Allowed category:
lead, customer_support, general, unknown

User request:
{user_text}
"""

    try:
        # Initial LLM call
        if provider_function:
            llm_response = provider_function(prompt)
            provider_name = "mock"
            failed_over = False
        else:
            provider_result = generate_with_failover(prompt)
            llm_response = provider_result["response"]
            provider_name = provider_result["provider"]
            failed_over = provider_result["failed_over"]

        # Validate and perform one repair if required
        def repair_callback(original, error):
            if repair_function:
                return repair_function(original, error)
            return repair_response(original, error)

        extracted = validate_with_repair(
            llm_response,
            repair_callback,
        )

        return {
            "status": "success",
            "provider": provider_name,
            "failed_over": failed_over,
            "routing": routing["route"],
            "result": extracted.model_dump(),
        }

    except Exception as error:
        # If provider calls or validation repair fail,
        # send the request to manual review.
        manual_review_queue.append({
            "request": routing["safe_text"],
            "error": str(error),
            "reason": "processing_failed",
        })

        return {
            "status": "manual_review",
            "reason": "processing_failed",
            "queue_size": len(manual_review_queue),
        }


def get_manual_review_items() -> list[dict[str, Any]]:
    """Return pending manual-review items."""
    return list(manual_review_queue)