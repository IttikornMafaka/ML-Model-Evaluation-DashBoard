from pydantic import BaseModel ,Field , ConfigDict
from typing import Literal # กำหนดค่าที่จะรับได้


# เก็บคำแนะนำแต่ละรายการ
class DataSuggestion(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    column : str|None 
    
    # ประเภทปัญหาหรือประเด็นที่ AI Advisor จะตรวจสอบและให้คำแนะนำเกี่ยวกับ Dataset
    issue_type : Literal[
        "missing_values",
        "outliers",
        "duplicate",
        "data_type",
        "high_cardinality",
        "constant_feature",
        "scaling",  
        "encoding",
    ]
    # Severity ระดับความรุนแรง
    severity : Literal["low","medium","high"] 
    description : str
    # หลักฐานจาก DataInspector   
    evidence : str 
    recommendation : str 
    methond : str 
    reason : str 
    
    
# รวบรวมคำแนะนำทั้งหมดจาก LLM ใช้รวบรวมคำแนะนำทั้งหมดที่ AI สร้างขึ้นในหนึ่งครั้ง
class SuggestionReport(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    summary : str 
    data_quality_status : Literal[
        "good",
        "need_review",
        "poor"
    ]
    suggestions : list[DataSuggestion]
    