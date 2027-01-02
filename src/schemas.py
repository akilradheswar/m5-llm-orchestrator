from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictStr,
    model_validator,
)


class MatchedLead(BaseModel):
    """Input contract received from Module 4."""

    model_config = ConfigDict(extra="forbid")

    record_id: StrictStr = Field(min_length=1)
    business_id: StrictStr | None

    match_confidence: StrictFloat = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False
    )

    priority_score: StrictFloat = Field(
        ge=0.0,
        le=100.0,
        allow_inf_nan=False
    )

    reason_codes: list[StrictStr]

    @model_validator(mode="after")
    def validate_unmatched_record(self):
        if self.business_id is None and self.match_confidence != 0.0:
            raise ValueError(
                "Unmatched records must have match_confidence = 0.0"
            )
        return self


class ExtractedAction(BaseModel):
    """Output contract produced by Module 5."""

    model_config = ConfigDict(extra="forbid")

    record_id: StrictStr
    category: StrictStr
    structured_fields: dict[str, Any]
    draft_text: StrictStr
    needs_human: StrictBool