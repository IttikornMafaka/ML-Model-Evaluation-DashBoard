from typing import Literal
import math
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report ,mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
from sklearn.utils.multiclass import unique_labels
from time import perf_counter
from sklearn.pipeline import Pipeline

from typing import Literal
import math


def rank_models(cv_results: dict,task: Literal["classification", "regression"]) -> list[dict]:

    leaderboard = []
    errors = {}

    # กำหนด Metric สำหรับจัดอันดับ
    if task == "classification":
        metric = "test_f1"
        reverse = True

    elif task == "regression":
        metric = "test_rmse"
        reverse = False

    else:
        raise ValueError(f"Unsupported task: {task}")

    # ตรวจสอบผลลัพธ์ของแต่ละ Model
    for model_name, result in cv_results.items():

        # Debug
        print(f"\nModel: {model_name}")
        print(f"Result: {result}")

        # ข้าม Model ที่ Train ไม่สำเร็จ
        if result.get("status") == "failed":

            errors[model_name] = result.get(
                "error",
                "Unknown training error"
            )

            continue

        # ตรวจสอบ Metrics
        metrics = result.get("metrics")

        if not isinstance(metrics, dict) or not metrics:

            errors[model_name] = (
                f"Missing metrics. "
                f"Available keys: {list(result.keys())}"
            )

            continue

        # ตรวจสอบ Metric ที่ใช้จัดอันดับ
        if metric not in metrics:

            errors[model_name] = (
                f"Missing metric: {metric}. "
                f"Available metrics: {list(metrics.keys())}"
            )

            continue

        # ดึงคะแนนเฉลี่ยจาก Cross Validation
        metric_summary = metrics[metric]

        if not isinstance(metric_summary, dict):

            errors[model_name] = (
                f"Invalid metric structure: {metric}"
            )

            continue

        score = metric_summary.get("mean")

        # ตรวจสอบคะแนน
        if score is None or not math.isfinite(score):

            errors[model_name] = (
                f"Invalid score: {score}"
            )

            continue

        # เพิ่ม Model เข้า Leaderboard
        leaderboard.append({"model_name": model_name,"metric": metric,"score": float(score),"metrics": metrics})

    # ตรวจสอบว่ามี Model สำเร็จอย่างน้อย 1 ตัว
    if not leaderboard:
        raise ValueError(
            f"No successful baseline models. "
            f"Errors: {errors}"
        )

    # เรียงอันดับ Model
    leaderboard.sort(
        key=lambda item: item["score"],
        reverse=reverse
    )

    # กำหนด Rank
    for rank, model in enumerate(
        leaderboard,
        start=1
    ):
        model["rank"] = rank

    return leaderboard

# ndarray ประเภทข้อมูล Array ของ NumPy ซึ่งสามารถจัดเก็บข้อมูลได้หลายมิติ
def evaluate_classification(y_test: pd.Series,y_pred: np.ndarray) -> dict:
    # 
    labels = unique_labels(y_test, y_pred) # unique_labels() คืนค่าเป็น np.ndarray เราจึงแปลงเป็น Python List เพื่อให้ง่ายต่อการส่งข้อมูลผ่าน JSON

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred,average="weighted",zero_division=0)),
        "recall": float(recall_score(y_test, y_pred,average="weighted",zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred,average="weighted",zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred,average="macro",zero_division=0)),

        "labels": labels.tolist(),

        "confusion_matrix": confusion_matrix(y_test, y_pred,labels=labels).tolist(),
        "classification_report": classification_report(y_test, y_pred,output_dict=True,zero_division=0)
    }
    
def evaluate_regression(y_test:pd.Series,y_pred:np.ndarray) -> dict :
    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test,y_pred)),
        "r2": float(r2_score(y_test,y_pred))
    }
    
def evaluate_model(pipeline:Pipeline,x_test:pd.DataFrame,y_test:pd.Series,task:Literal["classification","regression"]) -> dict :
    if task not in ["classification","regression"] : 
        raise ValueError(f"Unsupported task: {task}")
    
    start_time = perf_counter()
    
    y_pred = pipeline.predict(x_test)
    
    prediction_time = perf_counter() - start_time
    
    if task == "classification" :
        metrics = evaluate_classification(y_test, y_pred)
    elif task == "regression" :
        metrics = evaluate_regression(y_test,y_pred)
    return {
        "task": task,
        "metrics": metrics,
        "prediction_time": prediction_time
    }