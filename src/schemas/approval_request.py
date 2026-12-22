from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class SuggestionDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggestion_index: int = Field(ge=0)

    decision: Literal[
        "approved",
        "rejected",
        "modified"
    ]

    selected_method: str | None = None


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[SuggestionDecisionRequest]