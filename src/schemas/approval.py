from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from src.schemas.suggestion import DataSuggestion
from src.schemas.approval_request import ManualOperation


# เก็บผลการตัดสินใจของผู้ใช้
class SuggestionDecision(BaseModel):

    model_config = ConfigDict(extra="forbid")

    suggestion: DataSuggestion

    decision: Literal[
        "approved",
        "rejected",
        "modified"
    ]

    selected_method: str | None = None


# เก็บผลการอนุมัติทั้งหมด
class ApprovalReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    decisions: list[SuggestionDecision]

    additional_operations: list[ManualOperation] = Field(
        default_factory=list
    )