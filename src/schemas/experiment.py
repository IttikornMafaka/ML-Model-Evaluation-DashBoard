from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from datetime import datetime, timezone
from src.schemas.inspection import InspectionReport
from src.schemas.suggestion import SuggestionReport
from src.schemas.approval import ApprovalReport
from src.schemas.benchmark import BenchmarkReport
from src.schemas.model_advisor import ModelAdvisorReport

class ExperimentMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str

    experiment_name: str

    dataset_name: str

    total_rows: int = Field(gt=0)

    total_columns: int = Field(gt=0)

    target_column: str

    task: Literal["classification", "regression"]

    test_size: float = Field(ge=0.1, le=0.4)

    random_state: int = 42

    cv_folds: int = Field(default=5, ge=2)

    best_model: str

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
class ExperimentDetailResponse(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    
    metadata : ExperimentMetadata
    inspection : InspectionReport
    suggestions : SuggestionReport
    approval : ApprovalReport
    benchmark : BenchmarkReport
    model_advice : ModelAdvisorReport
    