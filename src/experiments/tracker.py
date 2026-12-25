import pandas as pd
from pathlib import Path
from uuid import UUID , uuid4
from pydantic import BaseModel
from src.schemas.experiment import ExperimentMetadata
from src.schemas.benchmark import BenchmarkReport
from sklearn.pipeline import Pipeline
from src.schemas.inspection import InspectionReport
from src.schemas.suggestion import SuggestionReport
from src.schemas.approval import ApprovalReport
from src.schemas.model_advisor import ModelAdvisorReport
from src.models.persistence import save_model, save_report , load_report



def create_experiment(base_path: str = "artifacts/experiments") -> tuple[str, Path]:

    # Generate unique experiment ID
    experiment_id = str(uuid4())

    # Create experiment path
    experiment_path = Path(base_path) / experiment_id

    # Create experiment directory
    experiment_path.mkdir(
        parents=True,
        exist_ok=False
    )

    return experiment_id, experiment_path

def save_experiment(
    experiment_path: Path,
    metadata: ExperimentMetadata,
    pipeline: Pipeline,
    inspection_report: InspectionReport,
    suggestion_report: SuggestionReport,
    approval_report: ApprovalReport,
    benchmark_report: BenchmarkReport,
    model_advice: ModelAdvisorReport
) -> Path:

    # บันทึก Model
    save_model(
        pipeline,
        str(experiment_path / "best_model.joblib")
    )

    # รวบรวม Reports ทั้งหมด
    reports = {
        "metadata.json": metadata,
        "inspection.json": inspection_report,
        "suggestions.json": suggestion_report,
        "approval.json": approval_report,
        "benchmark.json": benchmark_report,
        "model_advice.json": model_advice
    }

    # วนลูปบันทึก Report แต่ละตัว
    for file_name, report in reports.items():

        file_path = experiment_path / file_name

        save_report(report, str(file_path))

    return experiment_path

def get_experiment(experiment_id: str,base_path: str = "artifacts/experiments") -> dict[str, BaseModel]:

    # ตรวจสอบรูปแบบ Experiment ID
    experiment_id = str(UUID(experiment_id))

    # ค้นหา Directory ของ Experiment
    experiment_path = Path(base_path) / experiment_id

    if not experiment_path.is_dir():
        raise FileNotFoundError("Experiment does not exist")

    # จับคู่ชื่อไฟล์กับ Schema
    report_schemas = {
        "metadata": ExperimentMetadata,
        "inspection": InspectionReport,
        "suggestions": SuggestionReport,
        "approval": ApprovalReport,
        "benchmark": BenchmarkReport,
        "model_advice": ModelAdvisorReport
    }

    experiment = {}

    # โหลด Report ทั้งหมด
    for report_name, schema in report_schemas.items():

        file_path = experiment_path / f"{report_name}.json"

        experiment[report_name] = load_report(
            str(file_path),
            schema
        )

    return experiment

def list_experiments(base_path: str = "artifacts/experiments") -> list[ExperimentMetadata]:

    path = Path(base_path)

    experiments = []

    # ตรวจสอบว่ามี Directory หรือไม่
    if not path.exists():
        return experiments

    if not path.is_dir():
        raise ValueError("Experiment path is not a directory")

    # วนลูปทุก Experiment Directory
    for experiment_path in path.iterdir():

        if not experiment_path.is_dir():
            continue

        metadata_path = experiment_path / "metadata.json"

        # ข้าม Experiment ที่ไม่มี Metadata
        if not metadata_path.is_file():
            continue

        # โหลด Metadata
        metadata = load_report(
            str(metadata_path),
            ExperimentMetadata
        )

        experiments.append(metadata)

    # เรียงจาก Experiment ล่าสุดไปเก่าสุด
    experiments.sort(
        key=lambda item: item.created_at,
        reverse=True
    )

    return experiments

def compare_experiments(experiment_ids: list[str],base_path: str = "artifacts/experiments") -> list[dict]:

    # ต้องมีอย่างน้อย 2 Experiment ที่ไม่ซ้ำกัน
    if len(set(experiment_ids)) < 2:
        raise ValueError("At least two experiments are required")

    comparison = []

    for experiment_id in experiment_ids:

        # โหลดข้อมูลการทดลอง
        experiment = get_experiment(
            experiment_id,
            base_path
        )

        # ดึง Metadata และ Benchmark Report
        metadata = experiment["metadata"]
        benchmark = experiment["benchmark"]

        # ดึง Model อันดับหนึ่ง
        best_result = benchmark.leaderboard[0]

        # รวบรวมข้อมูล
        comparison.append({
            "experiment_id": metadata.experiment_id,
            "experiment_name": metadata.experiment_name,
            "dataset_name": metadata.dataset_name,
            "target_column": metadata.target_column,
            "task": metadata.task,
            "test_size": metadata.test_size,
            "random_state": metadata.random_state,
            "cv_folds": metadata.cv_folds,
            "best_model": benchmark.best_model,
            "primary_metric": best_result.metric,
            "cv_score": best_result.score,
            "cv_std": best_result.metrics[
                best_result.metric
            ].std,
            "training_time": benchmark.training_time,
            "prediction_time": (
                benchmark.final_evaluation.prediction_time
            ),
            "test_metrics": (
                benchmark.final_evaluation.metrics.model_dump()
            )
        })

    # ตรวจสอบว่าทุก Experiment เป็น Task เดียวกัน
    tasks = {
        experiment["task"]
        for experiment in comparison
    }

    if len(tasks) > 1:
        raise ValueError("Experiments must have the same task")

    return comparison


def build_experiment_metadata(
    experiment_id: str,
    experiment_name: str,
    file_path: str,
    dataframe: pd.DataFrame,
    target_column: str,
    test_size: float,
    benchmark_report: BenchmarkReport,
    random_state: int = 42
) -> ExperimentMetadata:

    return ExperimentMetadata(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        dataset_name=Path(file_path).name,
        total_rows=dataframe.shape[0],
        total_columns=dataframe.shape[1],
        target_column=target_column,
        task=benchmark_report.task,
        test_size=test_size,
        random_state=random_state,
        cv_folds=benchmark_report.cv_folds,
        best_model=benchmark_report.best_model
    )