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