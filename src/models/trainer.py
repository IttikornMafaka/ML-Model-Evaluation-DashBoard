import pandas as pd
import numpy as np
from time import perf_counter
from typing import Literal
from sklearn.model_selection import cross_validate,StratifiedKFold,KFold
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.models.pipeline import build_pipeline

def train_model(model:BaseEstimator,preprocessor:ColumnTransformer,x_train:pd.DataFrame,y_train:pd.Series) -> tuple[Pipeline,float] :
    pipeline = build_pipeline(preprocessor,model)
    
    start_time = perf_counter()
    
    pipeline.fit(x_train,y_train)
    
    training_time = perf_counter() - start_time
    return pipeline , training_time


def cross_validate_model(model:BaseEstimator,preprocesser:ColumnTransformer,x_train:pd.DataFrame,y_train:pd.Series,task:Literal["classification","regression"],cv:int=5,random_state:int=42)->dict :
    pipeline = build_pipeline(preprocesser,model)
    
    if task == "classification" :
        scoring = {
            "accuracy":"accuracy" ,
            "precision": "precision_weighted",
            "recall": "recall_weighted",
            "f1": "f1_weighted"
        }
        splitter = StratifiedKFold(n_splits=cv,shuffle=True,random_state=random_state)
        
    elif task == "regression" :
        scoring = {
            "r2":"r2",
            "mae" : "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error" 
        }
        splitter = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state
        )
    else :
        raise ValueError(f"Unsupported task: {task}")
    
    scores = cross_validate(
        pipeline,x_train,y_train,cv=splitter,scoring=scoring,error_score="raise"
    )
    return scores 

def summarize_cv_results(scores: dict) -> dict:

    summary = {}

    for metric, values in scores.items():

        values = np.asarray(values)

        # Convert Negative Error Metrics
        if metric in {"test_mae", "test_rmse"}:

            values = -values

        # Validate Scores
        if not np.all(np.isfinite(values)):

            raise ValueError(
                f"Invalid cross-validation scores: {metric}"
            )

        # Calculate Mean and Standard Deviation
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }

    return summary

def cross_validate_models(models: dict[str, BaseEstimator],preprocessor: ColumnTransformer,x_train: pd.DataFrame,y_train: pd.Series,task: Literal["classification", "regression"],cv: int = 5,random_state: int = 42) -> dict:

    results = {}

    for model_name, model in models.items():

        print(f"Evaluating {model_name}...")

        try:

            # Run Cross Validation
            scores = cross_validate_model(
                model=model,
                preprocessor=preprocessor,
                x_train=x_train,
                y_train=y_train,
                task=task,
                cv=cv,
                random_state=random_state
            )

            # Summarize Results
            summary = summarize_cv_results(
                scores
            )

            # Store Successful Results
            results[model_name] = {
                "status": "success",
                "metrics": summary
            }

        except Exception as e:

            print(f"Model failed: {model_name}")
            print(f"Error: {e}")

            # Store Failed Results
            results[model_name] = {
                "status": "failed",
                "error": str(e)
            }

    return results