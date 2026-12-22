import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Literal
from src.models.registry import get_models
from src.models.trainer import train_model,cross_validate_models
from src.models.evaluator import rank_models,evaluate_model


def benchmark_models(preprocesser:ColumnTransformer,x_test:pd.DataFrame,x_train:pd.DataFrame,y_train:pd.Series,y_test:pd.Series,task:Literal["classification","regression"],cv:int=5,random_state:int=42) -> tuple[Pipeline,dict] :
    models = get_models(task,random_state)
    
    result = cross_validate_models(
        models=models,
        preprocesser=preprocesser,
        x_train=x_train ,
        y_train=y_train,
        task=task ,
        cv=cv ,
        random_state=random_state
    )
    
    leaderboard = rank_models(result,task)
    
    if not leaderboard :
        raise ValueError("No valid model results available")
    
    best_model_name = leaderboard[0]["model_name"]
    
    best_model = models[best_model_name]
    
    train_pipeline, training_time = train_model(model=best_model,preprocessr=preprocesser,x_train=x_train,y_train=y_train)
    
    evaluation = evaluate_model(pipeline=train_pipeline,x_test=x_test,y_test=y_test,task=task)
    
    report = {
        "task": task,
        "cv_folds": cv,
        "total_models": len(models),
        "leaderboard": leaderboard,
        "cv_results": result,
        "best_model": best_model_name,
        "training_time": training_time,
        "final_evaluation": evaluation
    }
    
    return train_pipeline , report
