from typing import Literal
import math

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
    leaderboard.sort(
        key=lambda item: item["score"],
        reverse=reverse
    )

    # เพิ่มลำดับของ Model
    for rank, model in enumerate(leaderboard, start=1):
        model["rank"] = rank

    return leaderboard