from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class MetricSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float = Field(ge=0)
    
class CVResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "failed"]
    metrics: dict[str, MetricSummary] | None = None
    error: str | None = None
    
class LeaderboardEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    model_name: str
    metric: Literal["test_f1", "test_rmse"]
    score: float

    metrics: dict[str, MetricSummary]
    
class ClassificationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1_score: float = Field(ge=0, le=1)
    macro_f1: float = Field(ge=0, le=1)

    labels: list[str | int | float]
    confusion_matrix: list[list[int]]

    classification_report: dict[
        str, float | dict[str, float]
    ]
    
class RegressionMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mae: float = Field(ge=0)
    mse: float = Field(ge=0)
    rmse: float = Field(ge=0)
    r2: float
    
class FinalEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["classification", "regression"]

    metrics: ClassificationMetrics | RegressionMetrics

    prediction_time: float = Field(ge=0)
    
class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["classification", "regression"]

    cv_folds: int = Field(ge=2)

    total_models: int = Field(ge=1)

    leaderboard: list[LeaderboardEntry]

    cv_results: dict[str, CVResult]

    best_model: str

    training_time: float = Field(ge=0)

    final_evaluation: FinalEvaluation