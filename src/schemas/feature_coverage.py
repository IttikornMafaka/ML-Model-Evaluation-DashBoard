from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


# 1. Feature Issue


class FeatureIssue(BaseModel):

    model_config = ConfigDict(extra="forbid")

    column: str

    issue_type: Literal[
        "missing_values",
        "missing_encoding",
        "high_cardinality",
        "empty_feature"
    ]

    suggested_method: Literal[
        "median_imputation",
        "mode_imputation",
        "one_hot_encoding",
        "drop_column"
    ]

    reason: str



# 2. Feature Coverage Report


class FeatureCoverageReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ready_for_training: bool

    total_features: int = Field(ge=0)

    dropped_features: list[str] = Field(
        default_factory=list
    )

    remaining_features: list[str] = Field(
        default_factory=list
    )

    issues: list[FeatureIssue] = Field(
        default_factory=list
    )
    
class PreprocessingPreview(BaseModel):
    
    model_config = ConfigDict(extra="forbid")

    experiment_id: str

    total_suggestions: int = Field(ge=0)

    approved_count: int = Field(ge=0)

    rejected_count: int = Field(ge=0)

    modified_count: int = Field(ge=0)

    manual_operations_count: int = Field(ge=0)

    column_operations: dict[str, list[str]]

    coverage: FeatureCoverageReport