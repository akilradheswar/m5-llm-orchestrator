import json
from collections import deque
from typing import Any

from pydantic import ValidationError

from src.extractor import validate_with_repair
from src.providers import generate_with_failover
from src.router import redact_pii, route_request
from src.schemas import ExtractedAction, MatchedLead

manual_review_queue = deque()


# -----------------------------------------
# PII SANITIZATION
# -----------------------------------------

def sanitize_matched_lead_data(lead_data: dict) -> dict:
    """Redact PII from free-text fields while preserving identifiers."""

    safe_data = lead_data.copy()

    safe_data["reason_codes"] = [
        redact_pii(reason)
        for reason in safe_data.get("reason_codes", [])
    ]

    return safe_data


# -----------------------------------------
# REPAIR FUNCTIONS
# -----------------------------------------

def repair_response(original_response: str, error: str) -> str:

    repair_prompt = f"""
Fix the following invalid JSON response.

Original response:
{redact_pii(original_response)}

Validation error:
{redact_pii(error)}

Return ONLY valid JSON with these fields:
- intent
- status
- confidence
- summary
- category

Do not include explanations or Markdown.
"""

    result = generate_with_failover(repair_prompt)
    return result["response"]


def repair_matched_action(original_response: str, error: str) -> str:

    repair_prompt = f"""
Fix the following invalid JSON response.

Original response:
{redact_pii(original_response)}

Validation error:
{redact_pii(error)}

Return ONLY valid JSON with these fields:
- record_id
- category
- structured_fields
- draft_text
- needs_human

Do not include explanations or Markdown.
"""

    result = generate_with_failover(repair_prompt)
    return result["response"]


# -----------------------------------------
# PROCESS NORMAL USER REQUEST
# -----------------------------------------

def process_request(
    user_text: str,
    provider_function=None,
    repair_function=None
) -> dict[str, Any]:

    try:
        routing = route_request(user_text)

        if routing["route"] == "blocked":
            return {
                "status": "blocked",
                "reason": routing["reason"]
            }

        prompt = f"""
You are a structured business information extraction assistant.

Analyze the following request and return ONLY valid JSON.

Request:
{routing["safe_text"]}

Required JSON format:
{{
    "intent": "sales",
    "status": "success",
    "confidence": 0.95,
    "summary": "Short summary of the request",
    "category": "lead"
}}

Allowed intent values:
sales, support, lead_qualification, other

Allowed status values:
success, needs_review, rejected

Allowed category values:
lead, customer_support, general, unknown
"""

        if provider_function:
            llm_response = provider_function(prompt)
            provider_name = "mock"
            failed_over = False

        else:
            provider_result = generate_with_failover(prompt)
            llm_response = provider_result["response"]
            provider_name = provider_result["provider"]
            failed_over = provider_result["failed_over"]

        def repair_callback(original, error):

            if repair_function:
                return repair_function(original, error)

            return repair_response(original, error)

        extracted = validate_with_repair(
            llm_response,
            repair_callback
        )

        return {
            "status": "success",
            "provider": provider_name,
            "failed_over": failed_over,
            "routing": routing["route"],
            "result": extracted.model_dump()
        }

    except Exception as error:  # noqa: BLE001

        safe_error = redact_pii(str(error))

        print("MODULE 5 PROCESSING ERROR:", safe_error)

        manual_review_queue.append({
            "request": redact_pii(user_text),
            "error": safe_error,
            "reason": "processing_failed"
        })

        return {
            "status": "manual_review",
            "reason": "processing_failed",
            "queue_size": len(manual_review_queue)
        }


# -----------------------------------------
# PROCESS MATCHED LEAD FROM MODULE 4
# -----------------------------------------

def process_matched_lead(
    matched_lead: MatchedLead,
    provider_function=None,
    repair_function=None
) -> dict[str, Any]:

    """Process a MatchedLead received from Module 4."""

    try:

        lead_data = matched_lead.model_dump()

        safe_lead_data = sanitize_matched_lead_data(lead_data)

        prompt = f"""
You are a business lead extraction assistant.

Analyze the MatchedLead data received from Module 4.

MatchedLead:
{json.dumps(safe_lead_data, indent=2)}

Create an ExtractedAction using ONLY the supplied information.

Return ONLY valid JSON in this format:
{{
    "record_id": "{matched_lead.record_id}",
    "category": "lead",
    "structured_fields": {{}},
    "draft_text": "A concise business lead summary.",
    "needs_human": true
}}

Rules:
- Preserve the exact record_id.
- Do not invent missing business information.
- Put extracted information in structured_fields.
- Set needs_human to true when information is insufficient
  or requires human verification.
- Return valid JSON only.
"""

        if provider_function:

            llm_response = provider_function(prompt)
            provider_name = "mock"
            failed_over = False

        else:

            provider_result = generate_with_failover(prompt)
            llm_response = provider_result["response"]
            provider_name = provider_result["provider"]
            failed_over = provider_result["failed_over"]

        def repair_callback(original, error):

            if repair_function:
                return repair_function(original, error)

            return repair_matched_action(original, error)

        # Validate response with one repair attempt
        try:

            action_data = json.loads(llm_response)
            action = ExtractedAction.model_validate(action_data)

        except (ValidationError, ValueError, TypeError, KeyError) as first_error:

            repaired_response = repair_callback(
                llm_response,
                str(first_error)
            )

            action_data = json.loads(repaired_response)
            action = ExtractedAction.model_validate(action_data)

        # Ensure the record ID is preserved
        if action.record_id != matched_lead.record_id:
            raise ValueError(
                "Output record_id does not match input record_id"
            )

        return {
            "status": "success",
            "provider": provider_name,
            "failed_over": failed_over,
            "result": action.model_dump()
        }

    except Exception as error:  # noqa: BLE001

        safe_error = redact_pii(str(error))

        print("MODULE 5 MATCHED LEAD ERROR:", safe_error)

        manual_review_queue.append({
            "request": sanitize_matched_lead_data(
                matched_lead.model_dump()
            ),
            "error": safe_error,
            "reason": "processing_failed"
        })

        return {
            "status": "manual_review",
            "record_id": matched_lead.record_id,
            "reason": "processing_failed",
            "queue_size": len(manual_review_queue)
        }


# -----------------------------------------
# MANUAL REVIEW QUEUE
# -----------------------------------------

def get_manual_review_items() -> list[dict[str, Any]]:
    return list(manual_review_queue)