from pydantic import BaseModel, ConfigDict


class ModelAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str

    strengths: list[str]

    weaknesses: list[str]

    performance_analysis: str

    stability_analysis: str

    efficiency_analysis: str
    
class ModelRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_model: str

    reason: str

    trade_offs: list[str]

    limitations: list[str]

    next_steps: list[str]
    
class ModelAdvisorReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str

    model_analyses: list[ModelAnalysis]

    recommendation: ModelRecommendation