from pydantic import BaseModel, Field, ConfigDict


class DataOverview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_rows: int = Field(ge=0)
    total_columns: int = Field(ge=0)
    dataframe_shape: tuple[int, int]


class DescriptiveStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_value: dict[str, float | None]
    max_value: dict[str, float | None]
    mean_value: dict[str, float | None]
    median_value: dict[str, float | None]
    std_value: dict[str, float | None]


# ข้อมูลผลการตรวจสอบ Dataset
class InspectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overview: DataOverview

    data_types: dict[str, str]

    missing_values: dict[str, int]

    unique_values: dict[str, int]

    missing_percentage: dict[str, float]

    numerical_columns: list[str]

    categorical_columns: list[str]

    descriptive_statistics: DescriptiveStatistics

    outliers: dict[str, int]

    duplicate_rows: int = Field(ge=0)