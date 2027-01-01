# Module 5 — Integration Contract

## 1. Module Information

Module Name: Fault-Tolerant LLM Orchestrator

Module Number: 5

Core Technologies:
- Python
- Pydantic v2
- OpenAI
- Groq
- Gemini
- Pytest

## 2. Purpose

Module 5 provides a reliable LLM processing layer for the
Lead Intelligence Pipeline.

It receives requests from Module 4, processes them through
the orchestrator, validates the output, and returns
structured results.

## 3. Input Format

Module 5 expects a request in this format:

{
    "request_id": "REQ001",
    "user_input": "A customer wants information about our product."
}

## 4. Successful Output Format

{
    "request_id": "REQ001",
    "status": "success",
    "result": {
        "intent": "sales",
        "confidence": 0.95,
        "category": "lead",
        "summary": "Customer is interested in our product."
    }
}

## 5. Blocked Request Output

{
    "request_id": "REQ002",
    "status": "blocked",
    "reason": "Prompt injection detected"
}

## 6. Manual Review Output

{
    "request_id": "REQ003",
    "status": "manual_review",
    "reason": "Both LLM providers failed"
}

## 7. Module 5 Responsibilities

1. Deterministic-first request routing.
2. Prompt injection detection.
3. PII redaction before logging.
4. Primary LLM provider execution.
5. Secondary provider failover.
6. Structured output extraction.
7. Pydantic schema validation.
8. One validation repair retry.
9. Manual review dead-letter queue.
10. Automated evaluation and testing.

## 8. Error Handling

- Invalid input: Reject the request.
- Prompt injection: Block the request.
- Primary provider failure: Try secondary provider.
- Both providers fail: Send to manual review.
- Invalid structured output: Attempt one repair.
- Repair failure: Send to manual review.

## 9. Integration Responsibilities

Module 4:
- Owns the routing decision.
- Sends requests requiring LLM processing.
- Consumes Module 5 responses.

Module 5:
- Processes the received request.
- Performs extraction and validation.
- Handles provider failures.
- Returns structured results.

## 10. Communication Method

The communication method (REST API, Python package,
or message queue) must be agreed upon by both teams
before implementation.

## 11. Testing

Module 5 supports offline testing using pytest.

Current test status:
- 10 automated tests passed.
- Provider failover tested.
- Validation repair tested.
- Prompt injection blocking tested.
- Rate-limit retry tested.
- Manual review handling tested.

## 12. Expected Result

Module 5 provides reliable, validated, structured
LLM processing results for integration into the
Lead Intelligence Pipeline.