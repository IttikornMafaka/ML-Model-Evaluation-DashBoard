from typing import Literal
import math
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report ,mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
from sklearn.utils.multiclass import unique_labels
from time import perf_counter
from sklearn.pipeline import Pipeline

def rank_models(results: dict,task: Literal["classification", "regression"]) -> list[dict]:

    if task == "classification":
        metric = "test_f1"
        reverse = True

    elif task == "regression":
        metric = "test_rmse"
        reverse = False

    else:
        raise ValueError(f"Unsupported task: {task}")

    leaderboard = []

    for model_name, result in results.items():

        # ข้าม Model ที่ประเมินไม่สำเร็จ
        if result["status"] != "success":
            continue

        score = result["metrics"][metric]["mean"]

        # ข้ามคะแนนที่เป็น NaN หรือ Infinity
        if not math.isfinite(score):
            continue

        leaderboard.append({
            "model_name": model_name,
            "metric": metric,
            "score": score,
            "metrics": result["metrics"]
        })

    # จัดอันดับ Model
    leaderboard.sort(key=lambda item: item["score"],reverse=reverse)

    # เพิ่มลำดับของ Model
    for rank, model in enumerate(leaderboard, start=1):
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
    
    prediction_time = perf_counter - start_time
    
    if task == "classification" :
        metrics = evaluate_classification()
    elif task == "regression" :
        metrics = evaluate_regression()
    return {
        "task": task,
        "metrics": metrics,
        "prediction_time": prediction_time
    }