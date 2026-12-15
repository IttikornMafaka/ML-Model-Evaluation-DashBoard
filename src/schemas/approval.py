from pydantic import BaseModel , ConfigDict
from typing import Literal
from src.schemas.suggestion import DataSuggestion

class SuggestionDecision(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    suggestion : DataSuggestion
    
    decision : Literal["Approve","Reject","Modified"]
    
    selected_method : str | None
    
class ApprovalReport(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    
    decision : list[SuggestionDecision]