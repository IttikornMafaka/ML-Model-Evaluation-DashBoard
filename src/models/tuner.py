import pandas as pd
import math
from time import perf_counter
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,StratifiedKFold,KFold
from src.models.pipeline import build_pipeline
from src.models.param_registry import get_param_grid

def tune_model(model_name: str,model: BaseEstimator,preprocessor: ColumnTransformer,x_train: pd.DataFrame,y_train: pd.Series,task: str,cv: int = 5,random_state: int = 42) -> tuple[Pipeline, dict]:

    # 1. Build Pipeline
    pipeline = build_pipeline(preprocessor, model)

    # 2. Get Parameter Grid
    param_grid = get_param_grid(task, model_name)

    # 3. Configure Cross-validation and Scoring
    if task == "classification":

        cv_strategy = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state
        )

        scoring = "f1_weighted"

    elif task == "regression":

        cv_strategy = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state
        )

        scoring = "neg_root_mean_squared_error"

    else:
        raise ValueError(f"Unsupported task: {task}")

    # 4. Create GridSearchCV
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_strategy,
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    # 5. Run Hyperparameter Tuning
    start_time = perf_counter()

    grid_search.fit(x_train, y_train)

    tuning_time = perf_counter() - start_time

    # 6. Get best score
    best_score = float(grid_search.best_score_)

    if task == "regression":
        best_score = -best_score

    # 7. Create tuning result
    result = {
        "model_name": model_name,

        "best_params": grid_search.best_params_,

        "best_score": best_score,

        "metric": (
            "f1_weighted"
            if task == "classification"
            else "rmse"
        ),

        "total_combinations": len(
            grid_search.cv_results_["params"]
        ),

        "tuning_time": float(tuning_time),

        "refit_time": float(grid_search.refit_time_)
    }

    return grid_search.best_estimator_, result


def tune_top_models(leaderboard: list[dict],models: dict[str, BaseEstimator],preprocessor: ColumnTransformer,x_train: pd.DataFrame,y_train: pd.Series,task: str,cv: int = 5,random_state: int = 42) -> tuple[dict[str, Pipeline], list[dict]]:
    
    # 1. Select Top 3 Models
    top_models = leaderboard[:3]

    # 2. Create containers
    tuned_pipelines = {}
    tuning_results = []

    # 3. Tune each model
    for entry in top_models:

        model_name = entry["model_name"]
        baseline_score = entry["score"]

        try:
            model = models[model_name]

            pipeline, result = tune_model(
                model_name=model_name,
                model=model,
                preprocessor=preprocessor,
                x_train=x_train,
                y_train=y_train,
                task=task,
                cv=cv,
                random_state=random_state
            )

            # 4. Store trained pipeline
            tuned_pipelines[model_name] = pipeline

            # 5. Calculate improvement
            tuned_score = result["best_score"]

            if task == "classification":
                improvement = tuned_score - baseline_score
            else:
                improvement = baseline_score - tuned_score

            # 6. Store tuning results
            result["baseline_score"] = baseline_score
            result["improvement"] = improvement
            result["status"] = "success"

            tuning_results.append(result)

        except Exception as e:

            tuning_results.append({
                "model_name": model_name,
                "baseline_score": baseline_score,
                "status": "failed",
                "error": str(e)
            })

    return tuned_pipelines, tuning_results

def select_final_model(leaderboard: list[dict],tuning_results: list[dict],task: str) -> dict:

    if task not in ["classification", "regression"]:
        raise ValueError(f"Unsupported task: {task}")

    candidates = []

    # 1. Collect baseline models
    for entry in leaderboard:

        candidates.append({
            "model_name": entry["model_name"],
            "source": "baseline",
            "score": entry["score"],
            "best_params": {}
        })

    # 2. Collect successfully tuned models
    for result in tuning_results:

        if result["status"] != "success":
            continue

        candidates.append({
            "model_name": result["model_name"],
            "source": "tuned",
            "score": result["best_score"],
            "best_params": result["best_params"]
        })

    # 3. Filter invalid scores
    candidates = [
        candidate for candidate in candidates
        if math.isfinite(candidate["score"])
    ]

    # 4. Validate candidates
    if not candidates:
        raise ValueError("No valid models available")

    # 5. Select best model
    if task == "classification":

        best_model = max(
            candidates,
            key=lambda item: item["score"]
        )

    else:

        best_model = min(
            candidates,
            key=lambda item: item["score"]
        )

    return best_model