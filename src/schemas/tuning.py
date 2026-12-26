from typing import Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field


class TuningSuccess(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    status: Literal["success"]

    metric: Literal["f1_weighted", "rmse"]

    baseline_score: float
    best_score: float
    improvement: float

    best_params: dict[str, int | float | str | bool | None]

    total_combinations: int = Field(ge=1)
    tuning_time: float = Field(ge=0)
    refit_time: float = Field(ge=0)
    


class TuningFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    status: Literal["failed"]

    baseline_score: float
    error: str


class TuningReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["classification", "regression"]
    strategy: Literal["grid_search"] = "grid_search"
    
    results: list[
        Annotated[
            TuningSuccess | TuningFailure,
            Field(discriminator="status")
        ]
    ] = Field(min_length=1, max_length=3)
    

class TuningRequest(BaseModel):
    
    model_config = ConfigDict(extra="forbid")

    # ชื่อ Experiment ใหม่
    experiment_name: str = Field(min_length=1,max_length=100)

    # จำนวนโมเดลที่ต้องการ Tune
    top_k: int = Field(default=3,ge=1,le=3)
    
    
class TuningResponse(BaseModel):
    
    model_config = ConfigDict(extra="forbid")

    original_experiment_id: str

    experiment_id: str

    experiment_name: str

    best_model: str

    selection_source: Literal["baseline", "tuned"]

    baseline_score: float

    final_score: float

    improvement: float

    tuning_report: TuningReport