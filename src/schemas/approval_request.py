from typing import Literal
from pydantic import BaseModel, ConfigDict, Field , model_validator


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



# 2. Manual Operation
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


# 3. Approval Request
class ApprovalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # อนุมัติคำแนะนำทั้งหมด
    approve_all: bool = False

    # การตัดสินใจของผู้ใช้
    decisions: list[SuggestionDecisionRequest] = Field(
        default_factory=list
    )

    # คำสั่งเพิ่มเติมจากผู้ใช้
    additional_operations: list[ManualOperation] = Field(
        default_factory=list
    )

    # ตรวจสอบ Suggestion Index ซ้ำ
    @model_validator(mode="after")
    def validate_decisions(self):

        indexes = [
            item.suggestion_index
            for item in self.decisions
        ]

        if len(indexes) != len(set(indexes)):
            raise ValueError(
                "Duplicate suggestion indexes"
            )

        return self