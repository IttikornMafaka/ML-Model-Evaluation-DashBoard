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
    
    # ตรวจสอบว่ามี Parameter Grid หรือไม่
    if not param_grid:

        raise ValueError(f"No parameter grid for {model_name}")

    # ดึง Parameters ที่ Pipeline รองรับ
    available_params = pipeline.get_params(deep=True)

    # รองรับทั้ง Dictionary และ List of Dictionaries
    grids = (param_grid if isinstance(param_grid, list)else [param_grid])

    # ตรวจสอบชื่อ Parameters
    for grid in grids:

        for param_name in grid:

            if param_name not in available_params:

                raise ValueError(f"Invalid parameter '{param_name}' "f"for model '{model_name}'")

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
        n_jobs=4,
        refit=True,
        error_score="raise",
        verbose=1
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


def tune_top_models(leaderboard: list[dict],models: dict[str, BaseEstimator],preprocessor: ColumnTransformer,x_train: pd.DataFrame,y_train: pd.Series,task: str,cv: int = 5,random_state: int = 42,top_k: int = 3) -> tuple[dict[str, Pipeline], list[dict]]:

    # 1. Validate Top K

    if not 1 <= top_k <= 3:
        raise ValueError(
            "top_k must be between 1 and 3"
        )

    if not leaderboard:
        raise ValueError(
            "No baseline models available for tuning"
        )

    # 2. Select Top K Models

    top_models = leaderboard[:top_k]

    # 3. Initialize Containers
    

    tuned_pipelines = {}
    tuning_results = []

    # 4. Tune Each Model

    for entry in top_models:

        model_name = entry["model_name"]
        baseline_score = float(entry["score"])

        print("\n========== GRID SEARCH ==========")
        print(f"Model: {model_name}")
        print(f"Baseline Score: {baseline_score:.4f}")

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

            # 5. Calculate Improvement

            tuned_score = result["best_score"]

            if task == "classification":

                improvement = tuned_score - baseline_score

            elif task == "regression":

                improvement = baseline_score - tuned_score

            else:
                raise ValueError(f"Unsupported task: {task}")

            # 6. Update Tuning Result

            result["baseline_score"] = baseline_score
            result["improvement"] = float(improvement)
            result["status"] = "success"

            # 7. Store Pipeline and Results


            tuned_pipelines[model_name] = pipeline

            tuning_results.append(result)

            print(f"Best Score: {tuned_score:.4f}")
            print(f"Improvement: {improvement:.4f}")
            print(f"Best Parameters: {result['best_params']}")
            print(f"Tuning Time: {result['tuning_time']:.2f}s")

        except Exception as e:

            print(f"Tuning failed: {model_name}")
            print(f"Error: {e}")

            tuning_results.append({
                "model_name": model_name,
                "baseline_score": baseline_score,
                "status": "failed",
                "error": str(e)
            })

    # 8. Return Results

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