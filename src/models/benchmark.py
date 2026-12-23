import pandas as pd

from typing import Literal
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from src.models.registry import get_models
from src.models.trainer import train_model,cross_validate_models
from src.models.evaluator import rank_models,evaluate_model
from src.models.tuner import tune_top_models,select_final_model
from src.schemas.tuning import TuningReport

def benchmark_models(preprocessor: ColumnTransformer,x_train: pd.DataFrame,x_test: pd.DataFrame,y_train: pd.Series,y_test: pd.Series,task: Literal["classification", "regression"],cv: int = 5,random_state: int = 42,enable_tunning : bool=False) -> tuple[Pipeline, dict]:
    # 1. Load Model Registry
    models = get_models(
        task=task,
        random_state=random_state
    )

    # 2. Baseline Cross-validation
    cv_results = cross_validate_models(
        models,
        preprocessor,
        x_train,
        y_train,
        task,
        cv=cv,
        random_state=random_state
    )

    # 3. Rank Baseline Models
    leaderboard = rank_models(
        cv_results,
        task
    )

    if not leaderboard:
        raise ValueError("No successful baseline models")

    # 4. Hyperparameter Tuning: Top 3 Models
    # Initialize tuning results
    tuned_pipelines = {}
    tuning_results = []
    tuning_report = None
    
        # Run tuning only when enabled
    if enable_tuning:

        tuned_pipelines, tuning_results = tune_top_models(
            leaderboard=leaderboard,
            models=models,
            preprocessor=preprocessor,
            x_train=x_train,
            y_train=y_train,
            task=task,
            cv=cv,
            random_state=random_state
        )

    tuning_report = TuningReport(
        task=task,
        strategy="grid_search",
        results=tuning_results
    )

    # 5. Create Tuning Report
    tuning_report = TuningReport(
        task=task,
        strategy="grid_search",
        results=tuning_results
    )

    # 6. Select Final Best Model
    final_selection = select_final_model(
        leaderboard=leaderboard,
        tuning_results=tuning_results,
        task=task
    )

    best_model_name = final_selection["model_name"]

    # 7. Get Final Trained Pipeline
    if final_selection["source"] == "tuned":

        trained_pipeline = tuned_pipelines[best_model_name]

        training_time = next(
            result["refit_time"]
            for result in tuning_results
            if result["model_name"] == best_model_name
            and result["status"] == "success"
        )

    else:

        best_model = models[best_model_name]

        trained_pipeline, training_time = train_model(
            best_model,
            preprocessor,
            x_train,
            y_train
        )

    # 8. Evaluate on Test Set
    final_evaluation = evaluate_model(
        trained_pipeline,
        x_test,
        y_test,
        task
    )

    # 9. Create Benchmark Report
    benchmark_report = {
        "task": task,
        "cv_folds": cv,
        "total_models": len(models),
        "cv_results": cv_results,
        "leaderboard": leaderboard,
        "tuning_report": tuning_report.model_dump(),
        "final_selection": final_selection,
        "best_model": best_model_name,
        "training_time": training_time,
        "final_evaluation": final_evaluation
    }

    return trained_pipeline, benchmark_report