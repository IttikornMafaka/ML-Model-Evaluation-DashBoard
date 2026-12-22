from pydantic import BaseModel, ConfigDict, Field


class DatasetUploadResponse(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    
    dataset_id : str 
    file_name : str 
    total_rows : int = Field(gt=0)
    total_columns : int = Field(gt=0)
    column_names : list[str]
    