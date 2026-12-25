from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


# การตัดสินใจของผู้ใช้ต่อคำแนะนำ AI
class SuggestionDecisionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    suggestion_index: int = Field(ge=0)

    decision: Literal[
        "approved",
        "rejected",
        "modified"
    ]

    selected_method: str | None = None


# คำสั่งเพิ่มเติมที่ผู้ใช้กำหนดเอง
class ManualOperation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)

    method: Literal[
        "mean_imputation",
        "median_imputation",
        "mode_imputation",
        "one_hot_encoding",
        "ordinal_encoding",
        "standard_scaler",
        "minmax_scaler",
        "drop_column"
    ]


# ข้อมูลที่รับเข้ามาจาก API
class ApprovalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    decisions: list[SuggestionDecisionRequest]

    additional_operations: list[ManualOperation] = Field(
        default_factory=list
    )