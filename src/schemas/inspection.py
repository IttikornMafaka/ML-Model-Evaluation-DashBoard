from pydantic import BaseModel ,Field , ConfigDict

class DataOverview(BaseModel) : 
    model_config = ConfigDict(extra="forbid") # ไม่อนุญาตให้รับ Field ที่ไม่ได้ประกาศไว้ใน Schema
    
    total_rows : int = Field(ge=0) # กำหนดว่าค่าต้องมากกว่าหรือเท่ากับ 0
    total_columns : int = Field(ge=0)
    dataframe_shape : tuple[int,int]
    
    
class DataType(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    data_type : dict[str,str]
    
class MissingValue(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    missing_value : dict[str,str]
    
class UniqueValue(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    unique_value : dict[str,int]
    
class MissingValuePercentage(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    percentage : dict[str,float]
    
class NumericalColumns(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    numerical_columns : list[str]
    
class CategoricalColumns(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    categorical_columns : list[str]
    
class DescriptiveStatistics(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    minvalue : dict[str,float | None]
    maxvalue : dict[str,float | None]
    meanvalue : dict[str,float | None]
    medianvalue : dict[str,float | None]
    stdvalue : dict[str,float | None]
    
class Outlier(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    outlier : dict[str,int]
    
class Duplicate(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    duplicate : int = Field(ge=0)
    
class Inspect(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    overview: DataOverview
    data_types: DataType
    missing_values: MissingValue
    unique_values: UniqueValue
    missing_percentage: MissingValuePercentage
    numerical_columns: NumericalColumns
    categorical_columns: CategoricalColumns
    descriptive_statistics: DescriptiveStatistics
    outliers: Outlier
    duplicate_rows: Duplicate