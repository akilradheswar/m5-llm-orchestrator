from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.orchestrator import process_matched_lead
from src.schemas import MatchedLead

app = FastAPI(
    title="Module 5 - LLM Orchestrator API",
    description="Receives MatchedLead records from Module 4",
    version="2.0.0"
)


class MatchedLeadResponse(BaseModel):
    record_id: str
    status: str
    result: dict[str, Any] | None = None
    reason: str | None = None


@app.get("/")
def home():
    return {
        "module": "Module 5 - LLM Orchestrator",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "module": "Module 5"
    }


@app.post(
    "/matched-leads",
    response_model=MatchedLeadResponse,
    status_code=200
)
def receive_matched_lead(data: MatchedLead):

    try:
        output = process_matched_lead(data)

        return MatchedLeadResponse(
            record_id=data.record_id,
            status=output.get("status", "manual_review"),
            result=output.get("result"),
            reason=output.get("reason")
        )

    except Exception as error:  # noqa: BLE001
        print("MATCHED LEAD API ERROR:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Module 5 could not process the MatchedLead"
        )