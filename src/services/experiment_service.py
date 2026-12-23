from pathlib import Path
from uuid import UUID
import pandas as pd
from src.schemas.experiment_request import ExperimentCreateRequest,ExperimentCreateResponse , ExperimentComparisonRequest
from src.services.dataset_service import load_dataset , get_dataset_metadata
from src.data.preparation import validate_target,split_features_target,split_dataset
from src.experiments.tracker import create_experiment , save_experiment , build_experiment_metadata , list_experiments , get_experiment , compare_experiments 
from src.models.persistence import save_report , load_report
from src.data.inspector import DataInspector
from src.schemas.inspection import InspectionReport
from src.schemas.suggestion import SuggestionReport
from src.ai.data_advisor import generate_suggestions
from src.schemas.approval_request import ApprovalRequest
from src.schemas.approval import SuggestionDecision,ApprovalReport
from src.data.preprocessor import SUPPORTED_METHODS,validate_operation, build_preprocessor
from src.ai.model_advisor import generate_model_advice
from src.models.benchmark import benchmark_models
from src.schemas.benchmark import BenchmarkReport
from src.schemas.experiment import ExperimentMetadata , ExperimentDetailResponse


EXPERIMENT_DIR = Path("artifacts/experiments")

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
    x_train, x_test, y_train, y_test = split_dataset(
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

    # 2. Prepare Dataset
    x_train, x_test, y_train, y_test = (
        prepare_experiment_data(experiment_id)
    )

    # 3. Inspect Training Dataset
    inspector = DataInspector(x_train)
    raw_report = inspector.inspect()

    # 4. Validate Inspection Report
    inspection_report = InspectionReport.model_validate(
        raw_report
    )

    # 5. Generate AI Suggestions
    suggestion_report = generate_suggestions(
        inspection_report
    )

    # 6. Validate suggested columns
    for suggestion in suggestion_report.suggestions:

        column = suggestion.column

        if column is not None and column not in x_train.columns:
            raise ValueError(f"Invalid suggested column: {column}")

    # 7. Save Inspection Report
    save_report(
        inspection_report,
        str(experiment_path / "inspection.json")
    )

    # 8. Save Suggestion Report
    save_report(
        suggestion_report,
        str(experiment_path / "suggestions.json")
    )

    # 9. Return Suggestions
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

def approve_experiment_suggestions(experiment_id: str,request: ApprovalRequest) -> ApprovalReport:

    # 1. Load original suggestions
    suggestion_report = load_experiment_suggestions(
        experiment_id
    )

    suggestions = suggestion_report.suggestions

    decisions = []
    used_indexes = set()

    # 2. Validate total decisions
    if len(request.decisions) != len(suggestions):
        raise ValueError("All suggestions must be reviewed")

    # 3. Process user decisions
    for item in request.decisions:

        index = item.suggestion_index

        # Validate index
        if index < 0 or index >= len(suggestions):
            raise ValueError(f"Invalid suggestion index: {index}")

        # Check duplicate index
        if index in used_indexes:
            raise ValueError(f"Duplicate suggestion index: {index}")

        used_indexes.add(index)

        # Get original AI suggestion
        suggestion = suggestions[index]

        # Process decision
        if item.decision == "approved":
            selected_method = suggestion.method

        elif item.decision == "modified":
            selected_method = item.selected_method

            if selected_method is None:
                raise ValueError("Modified decision requires a method")

        else:
            selected_method = None

        # Validate supported method
        if item.decision != "rejected":
            if selected_method not in SUPPORTED_METHODS:
                raise ValueError(
                    f"Unsupported method: {selected_method}"
                )

        # Create SuggestionDecision
        decision = SuggestionDecision(
            suggestion=suggestion,
            decision=item.decision,
            selected_method=selected_method
        )

        decisions.append(decision)

    # 4. Get approved and modified suggestions
    approved_suggestions = [
        decision for decision in decisions
        if decision.decision in ["approved", "modified"]
    ]

    # 5. Validate preprocessing operations
    x_train, _, _, _ = prepare_experiment_data(experiment_id)

    validate_operation(x_train, approved_suggestions)

    # 6. Create ApprovalReport
    approval_report = ApprovalReport(
        decisions=decisions
    )

    # 7. Save ApprovalReport
    experiment_path = get_experiment_path(experiment_id)

    save_report(
        approval_report,
        str(experiment_path / "approval.json")
    )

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

    # 3. Get Approved Suggestions
    approved_suggestions = [
        decision
        for decision in approval_report.decisions
        if decision.decision in ["approved", "modified"]
    ]

    # 4. Build Preprocessor
    preprocessor = build_preprocessor(
        x_train,
        approved_suggestions
    )

    # 5. Run Model Benchmark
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

    # 6. Validate Benchmark Report
    benchmark_report = BenchmarkReport.model_validate(
        raw_report
    )

    # 7. Generate AI Model Advice
    model_advice = generate_model_advice(
        benchmark_report
    )

    # 8. Load Dataset Information
    dataframe = load_dataset(str(config.dataset_id))

    dataset_metadata = get_dataset_metadata(
        str(config.dataset_id)
    )

    # 9. Create Experiment Metadata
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

    # 10. Save Experiment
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