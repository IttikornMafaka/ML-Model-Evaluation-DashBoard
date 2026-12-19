from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression , LinearRegression
from sklearn.tree import DecisionTreeClassifier , DecisionTreeRegressor 
from sklearn.ensemble import RandomForestClassifier , RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier , KNeighborsRegressor
from sklearn.svm import SVC , SVR
from typing import Literal

def get_classification_models(random_state:int = 42) -> dict[str,BaseEstimator] :
    return {
        "logistic_regression": LogisticRegression(max_iter=1000,random_state=random_state) ,
        "decision_tree" : DecisionTreeClassifier(random_state=random_state) , 
        "random_forest" : RandomForestClassifier(n_estimators=100,random_state=42) ,
        "knn" : KNeighborsClassifier(n_neighbors=5) ,
        "svm" : SVC(kernel="rbf")
    }

def get_regression_models(random_state:int=42) -> dict[str:BaseEstimator] :
    return{
        "linear_regression" : LinearRegression(),
        "decision_tree" : DecisionTreeRegressor(random_state=random_state),
        "random_forest" : RandomForestRegressor(n_estimators=100,random_state=random_state),
        "knn" : KNeighborsRegressor(n_neighbors=5),
        "svr"  : SVR(kernel="rbf")
    }
    
def get_models(task:Literal["classification","regression"],random_state=42) -> dict[str,BaseEstimator] :
    if task == "classification" :
        return get_classification_models(random_state)
    elif task == "regression" :
        return get_regression_models(random_state)
    else :
        raise ValueError(f"Unsupported task: {task}")