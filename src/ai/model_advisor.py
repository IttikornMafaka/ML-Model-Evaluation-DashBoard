from langchain_core.output_parsers import PydanticOutputParser

from src.ai.llm import get_llm
from src.ai.prompts import get_model_advisor_prompt

from src.schemas.benchmark import BenchmarkReport
from src.schemas.model_advisor import ModelAdvisorReport


def get_model_advisor_chain():

    # Step 1: Create Output Parser
    parser = PydanticOutputParser(pydantic_object=ModelAdvisorReport)

    # Step 2: Get Prompt
    prompt = get_model_advisor_prompt()

    # Step 3: Add Format Instructions
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())

    # Step 4: Get LLM
    llm = get_llm()

    # Step 5: Create Chain
    chain = prompt | llm | parser

    return chain

def generate_model_advice(report: BenchmarkReport) -> ModelAdvisorReport:

    chain = get_model_advisor_chain()

    result = chain.invoke({
        "benchmark_report": report.model_dump_json(indent=2)
    })

    return result

def validate_model_advice(report: BenchmarkReport,advice: ModelAdvisorReport) -> None:

    # รวบรวมชื่อโมเดลที่ประเมินสำเร็จ
    valid_models = set()

    for model_name, result in report.cv_results.items():
        if result.status == "success":
            valid_models.add(model_name)

    # ตรวจสอบ Recommended Model
    recommended_model = advice.recommendation.recommended_model

    if recommended_model not in valid_models:
        raise ValueError(
            f"Invalid recommended model: {recommended_model}"
        )

    # ตรวจสอบว่าตรงกับ Best Model
    if recommended_model != report.best_model:
        raise ValueError(
            "Recommended model does not match best model"
        )

    # ตรวจสอบผลการวิเคราะห์แต่ละ Model
    analyzed_models = set()

    for analysis in advice.model_analyses:

        model_name = analysis.model_name

        if model_name not in valid_models:
            raise ValueError(
                f"Invalid analyzed model: {model_name}"
            )

        if model_name in analyzed_models:
            raise ValueError(
                f"Duplicate model analysis: {model_name}"
            )

        analyzed_models.add(model_name)

    # ตรวจสอบว่าวิเคราะห์ครบทุก Model
    if analyzed_models != valid_models:
        raise ValueError("Incomplete model analysis")