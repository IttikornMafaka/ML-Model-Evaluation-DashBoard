from pydantic import BaseModel, ConfigDict, Field
from uuid import UUID
from typing import Literal


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[
        dict[str, int | float | str | bool | None]
    ] = Field(min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: UUID
    model_name: str
    task: Literal["classification", "regression"]
    total_predictions: int = Field(ge=1)
    predictions: list[int | float | str | bool]
    prediction_time: float = Field(ge=0)