
from pathlib import Path
from uuid import UUID
import logging
from src.models.persistence import load_report, save_report
from langchain_core.exceptions import OutputParserException
from huggingface_hub.errors import HfHubHTTPError
from src.ai.fallback_advisor import generate_fallback_report
import pandas as pd
from sklearn.compose import ColumnTransformer
from src.ai.rule_advisor import generate_rule_suggestions
from src.ai.suggestion_merger import merge_suggestions
from src.ai.data_advisor import generate_suggestions
from src.ai.model_advisor import generate_model_advice
from src.data.inspector import DataInspector
from src.data.preparation import split_dataset, split_features_target, validate_target
from src.data.preprocessor import SUPPORTED_METHODS, build_preprocessor , collect_operations , validate_conflicting_operations
from src.experiments.tracker import build_experiment_metadata,compare_experiments,create_experiment,get_experiment,list_experiments,save_experiment
from src.models.benchmark import benchmark_models
from src.models.persistence import load_report, save_report
from src.schemas.approval import ApprovalReport, SuggestionDecision
from src.schemas.approval_request import ApprovalRequest
from src.schemas.benchmark import BenchmarkReport
from src.schemas.experiment import ExperimentDetailResponse, ExperimentMetadata
from src.schemas.experiment_request import ExperimentComparisonRequest,ExperimentCreateRequest,ExperimentCreateResponse
from src.schemas.inspection import InspectionReport
from src.schemas.suggestion import SuggestionReport , DataSuggestion
from src.services.dataset_service import get_dataset_metadata, load_dataset
from src.schemas.feature_coverage import PreprocessingPreview
from src.data.feature_coverage import check_feature_coverage
from src.schemas.tuning import TuningRequest,TuningReport,TuningResponse
from src.models.tuner import tune_top_models,select_final_model
from src.models.registry import get_models
from src.models.trainer import train_model
from src.models.evaluator import evaluate_model

EXPERIMENT_DIR = Path("artifacts/experiments")
logger = logging.getLogger(__name__)

def initialize_experiment(request: ExperimentCreateRequest) -> ExperimentCreateResponse:

    # Step 1: Load Dataset
    dataframe = load_dataset(str(request.dataset_id))

    # Step 2: Validate Target
    validate_target(
        dataframe,
        request.target_column,
        request.task
    )

    # Step 3: Split Features and Target
    x, y = split_features_target(
        dataframe,
        request.target_column
    )

    # Step 4: Validate Train/Test Split
    split_dataset(
        x=x,
        y=y,
        task=request.task,
        test_size=request.test_size,
        random_state=request.random_state
    )

    # Step 5: Create Experiment
    experiment_id, experiment_path = create_experiment()

    # Step 6: Save Experiment Configuration
    save_report(
        request,
        str(experiment_path / "config.json")
    )

    # Step 7: Return Response
    return ExperimentCreateResponse(
        experiment_id=experiment_id,
        status="created"
    )


def get_experiment_path(experiment_id: str) -> Path:

    # Validate UUID
    experiment_id = str(UUID(experiment_id))

    # Create experiment path
    experiment_path = EXPERIMENT_DIR / experiment_id

    # Validate directory
    if not experiment_path.is_dir():
        raise FileNotFoundError(
            f"Experiment not found: {experiment_id}"
        )

    return experiment_path


def load_experiment_config(experiment_id: str) -> ExperimentCreateRequest:

    # Get experiment directory
    experiment_path = get_experiment_path(experiment_id)

    # Get configuration file
    config_path = experiment_path / "config.json"

    # Load and validate configuration
    config = load_report(
        str(config_path),
        ExperimentCreateRequest
    )

    return config


def prepare_experiment_data(experiment_id: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

    # 1. Load Experiment Configuration
    config = load_experiment_config(experiment_id)

    # 2. Load Dataset
    dataframe = load_dataset(str(config.dataset_id))

    # 3. Validate Target
    validate_target(
        dataframe,
        config.target_column,
        config.task
    )

    # 4. Split Features and Target
    x, y = split_features_target(
        dataframe,
        config.target_column
    )

    # 5. Split Training and Testing Dataset
    x_train, x_test, y_train, y_test = split_dataset(
        x=x,
        y=y,
        task=config.task,
        test_size=config.test_size,
        random_state=config.random_state
    )

    # 6. Return Dataset
    return x_train, x_test, y_train, y_test


def generate_experiment_suggestions(experiment_id: str) -> SuggestionReport:


    # 1. Get Experiment Path

    experiment_path = get_experiment_path(experiment_id)


    # 2. Prepare Training Dataset

    x_train, _, _, _ = prepare_experiment_data(experiment_id)

    # 3. Inspect Training Dataset

    inspector = DataInspector(x_train)

    raw_report = inspector.inspect()

    # 4. Validate Inspection Report

    inspection_report = InspectionReport.model_validate(raw_report)

    # 5. Generate Rule-Based Suggestions

    rule_suggestions = generate_rule_suggestions(x_train=x_train)

    print("\n========== RULE SUGGESTIONS ==========")

    for suggestion in rule_suggestions:

        print(
            f"{suggestion.column} -> "
            f"{suggestion.method}"
        )

    print("Total:", len(rule_suggestions))

    # 6. Generate AI Suggestions
    
    try : 
        ai_report = generate_suggestions(inspection_report)
    except (OutputParserException,HfHubHTTPError,TimeoutError,ConnectionError) as error :
        logger.warning("AI Advisor unavailable (%s).""Using rule-based suggestions.",type(error).__name__)
        
    else :

        # 7. Merge AI and Rule-Based Suggestions

        merged_suggestions = merge_suggestions(x_train=x_train,ai_suggestions=ai_report.suggestions,rule_suggestions=rule_suggestions)

        # 8. Create Final Suggestion Report

        suggestion_report = SuggestionReport(summary=ai_report.summary,data_quality_status=ai_report.data_quality_status,suggestions=merged_suggestions)

    # 9. Save Inspection Report

    save_report(
        inspection_report,
        str(experiment_path / "inspection.json")
    )

    # 10. Save Suggestion Report

    save_report(
        suggestion_report,
        str(experiment_path / "suggestions.json")
    )

    # 11. Return Final Report

    return suggestion_report


def load_experiment_suggestions(experiment_id: str) -> SuggestionReport:

    # Get experiment directory
    experiment_path = get_experiment_path(experiment_id)

    # Get suggestion file
    suggestion_path = experiment_path / "suggestions.json"

    # Load original AI suggestions
    suggestions = load_report(
        str(suggestion_path),
        SuggestionReport
    )

    return suggestions


def _build_approved_preprocessor(x_train: pd.DataFrame,approval_report: ApprovalReport,) -> ColumnTransformer:
    """Use the same operations for approval validation and training."""
    approved_suggestions = [
        decision
        for decision in approval_report.decisions
        if decision.decision in {"approved", "modified"}
    ]
    return build_preprocessor(
        x_train=x_train,
        approved_suggestions=approved_suggestions,
        additional_operations=approval_report.additional_operations,
    )

def resolve_decisions(suggestions: list[DataSuggestion],request: ApprovalRequest) -> list[SuggestionDecision]:

    # เก็บผลลัพธ์การตัดสินใจทั้งหมด
    resolved_decisions = []

    # เก็บ Decision ที่ผู้ใช้กำหนดเองตาม Index
    decision_map = {}

    # 1. Validate User Decisions


    for item in request.decisions:

        index = item.suggestion_index

        # ตรวจสอบ Index
        if index < 0 or index >= len(suggestions):
            raise ValueError(
                f"Invalid suggestion index: {index}"
            )

        # ตรวจสอบ Index ซ้ำ
        if index in decision_map:
            raise ValueError(
                f"Duplicate suggestion index: {index}"
            )

        decision_map[index] = item


    # 2. Validate Manual Approval Mode


    if not request.approve_all:

        if len(decision_map) != len(suggestions):

            raise ValueError(
                f"All suggestions must be reviewed. "
                f"Expected {len(suggestions)}, "
                f"received {len(decision_map)}"
            )

    # 3. Resolve Each Suggestion


    for index, suggestion in enumerate(suggestions):

        user_decision = decision_map.get(index)

        # กรณีผู้ใช้กำหนด Decision เอง
        if user_decision is not None:

            decision = user_decision.decision

            if decision == "approved":

                selected_method = suggestion.method

            elif decision == "modified":

                selected_method = user_decision.selected_method

                if not selected_method:
                    raise ValueError(
                        "Modified decision requires a method"
                    )

            elif decision == "rejected":

                selected_method = None

            else:

                raise ValueError(
                    f"Invalid decision: {decision}"
                )

        # กรณีผู้ใช้เลือก Approve All
        elif request.approve_all:

            decision = "approved"
            selected_method = suggestion.method

        else:

            raise ValueError(
                f"Missing decision for suggestion: {index}"
            )

        # 4. Validate Selected Method


        if decision != "rejected":

            if selected_method not in SUPPORTED_METHODS:

                raise ValueError(
                    f"Unsupported method: {selected_method}"
                )


        # 5. Create Suggestion Decision


        resolved_decision = SuggestionDecision(
            suggestion=suggestion,
            decision=decision,
            selected_method=selected_method
        )

        resolved_decisions.append(resolved_decision)

    # 6. Return All Decisions
   

    return resolved_decisions


def preview_preprocessing(experiment_id: str,request: ApprovalRequest) -> PreprocessingPreview:

    # 1. Load Suggestion Report

    suggestion_report = load_experiment_suggestions(
        experiment_id
    )

    # 2. Prepare Training Dataset

    x_train, _, _, _ = prepare_experiment_data(
        experiment_id
    )

    # 3. Resolve User Decisions

    decisions = resolve_decisions(
        suggestions=suggestion_report.suggestions,
        request=request
    )

    # 4. Filter Approved and Modified Suggestions

    approved_suggestions = [
        decision
        for decision in decisions
        if decision.decision in {"approved", "modified"}
    ]

    # 5. Collect Preprocessing Operations

    column_operations = collect_operations(
        x_train=x_train,
        approved_suggestions=approved_suggestions,
        additional_operations=request.additional_operations
    )

    # 6. Validate Conflicting Operations

    validate_conflicting_operations(
        column_operations
    )

    # 7. Check Feature Coverage

    coverage = check_feature_coverage(
        x_train=x_train,
        column_operations=column_operations
    )

    # 8. Calculate Decision Statistics

    approved_count = sum(
        1
        for decision in decisions
        if decision.decision == "approved"
    )

    rejected_count = sum(
        1
        for decision in decisions
        if decision.decision == "rejected"
    )

    modified_count = sum(
        1
        for decision in decisions
        if decision.decision == "modified"
    )

    # 9. Create Preview Response


    preview = PreprocessingPreview(
        experiment_id=str(experiment_id),

        total_suggestions=len(
            suggestion_report.suggestions
        ),

        approved_count=approved_count,

        rejected_count=rejected_count,

        modified_count=modified_count,

        manual_operations_count=len(
            request.additional_operations
        ),

        column_operations=column_operations,

        coverage=coverage
    )

    # 10. Return Preview


    return preview



def approve_experiment_suggestions(experiment_id: str,request: ApprovalRequest) -> ApprovalReport:

    # 1. Load Suggestions


    suggestion_report = load_experiment_suggestions(
        experiment_id
    )


    # 2. Resolve User Decisions


    decisions = resolve_decisions(
        suggestions=suggestion_report.suggestions,
        request=request
    )

    # 3. Create Approval Report


    approval_report = ApprovalReport(
        decisions=decisions,
        additional_operations=request.additional_operations
    )


    # 4. Prepare Training Dataset


    x_train, _, _, _ = prepare_experiment_data(
        experiment_id
    )


    # 5. Validate Preprocessing Operations


    _build_approved_preprocessor(
        x_train,
        approval_report
    )

    # 6. Save Approval Report


    experiment_path = get_experiment_path(
        experiment_id
    )

    save_report(
        approval_report,
        str(experiment_path / "approval.json")
    )

    # 7. Return Approval Report

    return approval_report


def load_experiment_approval(experiment_id: str) -> ApprovalReport:

    experiment_path = get_experiment_path(experiment_id)

    approval_path = experiment_path / "approval.json"

    approval_report = load_report(
        str(approval_path),
        ApprovalReport
    )

    return approval_report


def run_experiment(experiment_id: str) -> BenchmarkReport:

    # 1. Load Experiment Information
    experiment_path = get_experiment_path(experiment_id)

    config = load_experiment_config(experiment_id)

    approval_report = load_experiment_approval(experiment_id)

    suggestion_report = load_experiment_suggestions(
        experiment_id
    )

    inspection_report = load_report(
        str(experiment_path / "inspection.json"),
        InspectionReport
    )

    # 2. Prepare Dataset
    x_train, x_test, y_train, y_test = (
        prepare_experiment_data(experiment_id)
    )

    # 3. Rebuild the pipeline from the saved approval, including manual steps.
    preprocessor = _build_approved_preprocessor(x_train, approval_report)

    # 4. Run Model Benchmark
    trained_pipeline, raw_report = benchmark_models(
        preprocessor=preprocessor,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        task=config.task,
        cv=config.cv_folds,
        random_state=config.random_state,
        enable_tuning=config.enable_tuning
    )

    # 5. Validate Benchmark Report
    benchmark_report = BenchmarkReport.model_validate(
        raw_report
    )

    # 6. Generate AI Model Advice
    model_advice = generate_model_advice(
        benchmark_report
    )

    # 7. Load Dataset Information
    dataframe = load_dataset(str(config.dataset_id))

    dataset_metadata = get_dataset_metadata(
        str(config.dataset_id)
    )

    # 8. Create Experiment Metadata
    metadata = build_experiment_metadata(
        experiment_id=experiment_id,
        experiment_name=config.experiment_name,
        file_path=dataset_metadata.file_name,
        dataframe=dataframe,
        target_column=config.target_column,
        test_size=config.test_size,
        benchmark_report=benchmark_report,
        random_state=config.random_state
    )

    # 9. Save Experiment
    save_experiment(
        experiment_path,
        metadata,
        trained_pipeline,
        inspection_report,
        suggestion_report,
        approval_report,
        benchmark_report,
        model_advice
    )

    return benchmark_report


def get_experiment_history() -> list[ExperimentMetadata]:

    experiments = list_experiments()

    return experiments


def get_experiment_detail(experiment_id: str) -> ExperimentDetailResponse:

    # Load experiment reports
    experiment = get_experiment(experiment_id)

    # Validate response structure
    return ExperimentDetailResponse.model_validate(experiment)


def compare_experiment_results(request: ExperimentComparisonRequest) -> list[dict]:

    # Convert UUID to string
    experiment_ids = [
        str(experiment_id)
        for experiment_id in request.experiment_ids
    ]

    # Validate duplicate experiment IDs
    if len(experiment_ids) != len(set(experiment_ids)):
        raise ValueError("Duplicate experiment IDs")

    # Compare experiments
    results = compare_experiments(experiment_ids)

    return results


def get_experiment_model_path(experiment_id: str) -> Path:

    # Get experiment directory
    experiment_path = get_experiment_path(experiment_id)

    # Get model file path
    model_path = experiment_path / "best_model.joblib"

    # Validate model file
    if not model_path.is_file():
        raise FileNotFoundError(
            "Trained model not found"
        )

    return model_path

def load_baseline_report(experiment_id: str) -> BenchmarkReport:

    # 1. Load Experiment Detail
    experiment = get_experiment_detail(
        experiment_id
    )

    # 2. Find Benchmark Report
    for field_name in type(experiment).model_fields:

        value = getattr(experiment, field_name)

        if isinstance(value, BenchmarkReport):
            return value

    raise ValueError(
        "Benchmark report not found. "
        "Please run the baseline experiment first."
    )
    
def tune_experiment(experiment_id: str,request: TuningRequest) -> TuningResponse:

    # 1. Load Original Experiment

    original_path = get_experiment_path(
        experiment_id
    )

    config = load_experiment_config(
        experiment_id
    )

    baseline_report = load_baseline_report(
        experiment_id
    )

    approval_report = load_experiment_approval(
        experiment_id
    )

    suggestion_report = load_experiment_suggestions(
        experiment_id
    )

    inspection_report = load_report(
        str(original_path / "inspection.json"),
        InspectionReport
    )

    # 2. Load Baseline Leaderboard

    leaderboard = [
        entry.model_dump()
        for entry in baseline_report.leaderboard
    ]

    if not leaderboard:
        raise ValueError(
            "No baseline models available for tuning"
        )

    if baseline_report.task != config.task:
        raise ValueError(
            "Baseline task does not match experiment config"
        )

    if baseline_report.cv_folds != config.cv_folds:
        raise ValueError(
            "Cross-validation configuration has changed"
        )

    # คะแนนของ Baseline อันดับ 1
    baseline_score = float(
        leaderboard[0]["score"]
    )

    # 3. Prepare Original Dataset

    x_train, x_test, y_train, y_test = (
        prepare_experiment_data(experiment_id)
    )

    # 4. Rebuild Approved Preprocessor

    preprocessor = _build_approved_preprocessor(
        x_train,
        approval_report
    )

    # 5. Load Model Registry
    

    models = get_models(
        task=config.task,
        random_state=config.random_state
    )

    # 6. Tune Top K Models

    tuned_pipelines, tuning_results = tune_top_models(
        leaderboard=leaderboard,
        models=models,
        preprocessor=preprocessor,
        x_train=x_train,
        y_train=y_train,
        task=config.task,
        cv=config.cv_folds,
        random_state=config.random_state,
        top_k=request.top_k
    )

    if not tuning_results:

        raise ValueError(
            "Hyperparameter tuning produced no results"
        )

    # 7. Create Tuning Report

    tuning_report = TuningReport(
        task=config.task,
        strategy="grid_search",
        results=tuning_results
    )

    # 8. Select Final Model

    final_selection = select_final_model(
        leaderboard=leaderboard,
        tuning_results=tuning_results,
        task=config.task
    )

    best_model_name = final_selection["model_name"]

    final_score = float(
        final_selection["score"]
    )

    # 9. Retrieve or Train Final Pipeline

    if final_selection["source"] == "tuned":

        trained_pipeline = tuned_pipelines[
            best_model_name
        ]

        training_time = next(
            result["refit_time"]
            for result in tuning_results
            if result["model_name"] == best_model_name
            and result["status"] == "success"
        )

    else:

        trained_pipeline, training_time = train_model(
            model=models[best_model_name],
            preprocessor=preprocessor,
            x_train=x_train,
            y_train=y_train
        )

    # 10. Final Evaluation

    final_evaluation = evaluate_model(
        trained_pipeline,
        x_test,
        y_test,
        config.task
    )

    # 11. Calculate Overall Improvement

    if config.task == "classification":

        improvement = final_score - baseline_score

    else:

        improvement = baseline_score - final_score

    # 12. Create Updated Benchmark Report

    benchmark_report = BenchmarkReport(
        task=config.task,

        cv_folds=config.cv_folds,

        total_models=baseline_report.total_models,

        cv_results=baseline_report.cv_results,

        leaderboard=baseline_report.leaderboard,

        tuning_report=tuning_report,

        final_selection=final_selection,

        best_model=best_model_name,

        training_time=float(training_time),

        final_evaluation=final_evaluation
    )

    # 13. Generate Model Advice

    model_advice = generate_model_advice(
        benchmark_report
    )

    # 14. Create New Experiment Configuration

    new_config = ExperimentCreateRequest.model_validate({
        **config.model_dump(),
        "experiment_name": request.experiment_name,
        "enable_tuning": True
    })

    # 15. Create New Experiment

    new_experiment_id, new_experiment_path = (
        create_experiment()
    )

    save_report(
        new_config,
        str(new_experiment_path / "config.json")
    )

    # Save Tuning Configuration
    save_report(
        request,
        str(new_experiment_path / "tuning_request.json")
    )

    # 16. Build Experiment Metadata

    dataframe = load_dataset(
        str(config.dataset_id)
    )

    dataset_metadata = get_dataset_metadata(
        str(config.dataset_id)
    )

    metadata = build_experiment_metadata(
        experiment_id=str(new_experiment_id),

        experiment_name=request.experiment_name,

        file_path=dataset_metadata.file_name,

        dataframe=dataframe,

        target_column=config.target_column,

        test_size=config.test_size,

        benchmark_report=benchmark_report,

        random_state=config.random_state
    )

    # 17. Save New Experiment

    save_experiment(
        new_experiment_path,
        metadata,
        trained_pipeline,
        inspection_report,
        suggestion_report,
        approval_report,
        benchmark_report,
        model_advice
    )

    # 18. Create and Save Response
    
    response = TuningResponse(
        original_experiment_id=str(experiment_id),

        experiment_id=str(new_experiment_id),

        experiment_name=request.experiment_name,

        best_model=best_model_name,

        selection_source=final_selection["source"],

        baseline_score=baseline_score,

        final_score=final_score,

        improvement=float(improvement),

        tuning_report=tuning_report
    )

    save_report(
        response,
        str(new_experiment_path / "tuning_response.json")
    )

    return response