from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from uuid import UUID


class ExperimentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: UUID

    experiment_name: str = Field(min_length=1, max_length=100)

    target_column: str = Field(min_length=1)

    task: Literal["classification", "regression"]

    test_size: float = Field(default=0.2, ge=0.1, le=0.4)

    random_state: int = Field(default=42, ge=0, le=4294967295)

    cv_folds: int = Field(default=5, ge=2, le=10)

    enable_tuning: bool = False


class ExperimentCreateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: UUID
    status: Literal["created"]
    
class ExperimentComparisonRequest(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    
    experiment_ids : list[UUID] = Field(min_length=2,max_length=10)
    