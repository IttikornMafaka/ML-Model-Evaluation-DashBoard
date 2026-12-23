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

def validate_tuning_analysis(report: BenchmarkReport,advice: ModelAdvisorReport) -> None:

    # 1. Get successfully tuned models
    successful_models = set()

    if report.tuning_report is not None:

        successful_models = {
            result.model_name
            for result in report.tuning_report.results
            if result.status == "success"
        }

    # 2. Get AI tuning analyses
    analyzed_models = [
        analysis.model_name
        for analysis in advice.tuning_analyses
    ]

    # 3. Validate model existence
    for model_name in analyzed_models:

        if model_name not in successful_models:
            raise ValueError(
                f"Invalid tuning analysis: {model_name}"
            )

    # 4. Validate duplicate analysis
    if len(analyzed_models) != len(set(analyzed_models)):
        raise ValueError("Duplicate tuning analysis")

    # 5. Validate completeness
    if set(analyzed_models) != successful_models:
        raise ValueError("Incomplete tuning analysis")

def generate_model_advice(report: BenchmarkReport) -> ModelAdvisorReport:

    chain = get_model_advisor_chain()

    result = chain.invoke({
        "benchmark_report": report.model_dump_json(indent=2)
    })

    return result

def validate_model_advice(report: BenchmarkReport,advice: ModelAdvisorReport) -> None:

    # 1. Get successful baseline models
    valid_models = {
        entry.model_name
        for entry in report.leaderboard
    }

    # 2. Get AI analyzed models
    analyzed_models = [
        analysis.model_name
        for analysis in advice.model_analyses
    ]

    # 3. Validate model existence
    for model_name in analyzed_models:

        if model_name not in valid_models:
            raise ValueError(
                f"Invalid analyzed model: {model_name}"
            )

    # 4. Validate duplicate analysis
    if len(analyzed_models) != len(set(analyzed_models)):
        raise ValueError("Duplicate model analysis")

    # 5. Validate analysis completeness
    if set(analyzed_models) != valid_models:
        raise ValueError("Incomplete model analysis")

    # 6. Validate recommended model
    if advice.recommendation.recommended_model != report.best_model:
        raise ValueError(
            "AI recommendation does not match best model"
        )

    # 7. Validate tuning analysis
    validate_tuning_analysis(report, advice)