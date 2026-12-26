def get_classification_params() -> dict:
    
    return {

        "logistic_regression": {

            "model__C": [0.1, 1, 10],

            "model__solver": ["lbfgs"],

            "model__max_iter": [1000]
        },

        "decision_tree": {

            "model__max_depth": [5, 10, None],

            "model__min_samples_split": [2, 5],

            "model__min_samples_leaf": [1, 2],

            "model__criterion": ["gini", "entropy"]
        },

        "random_forest": {

            "model__n_estimators": [100, 200],

            "model__max_depth": [5, 10, None],

            "model__min_samples_split": [2, 5],

            "model__min_samples_leaf": [1, 2]
        },

        "knn": {

            "model__n_neighbors": [3, 5, 7, 9],

            "model__weights": ["uniform", "distance"],

            "model__p": [1, 2]
        },

        "svm": [

            {
                "model__C": [0.1, 1, 10],

                "model__kernel": ["linear"]
            },

            {
                "model__C": [0.1, 1, 10],

                "model__kernel": ["rbf"],

                "model__gamma": ["scale", "auto"]
            }
        ]
    }
    
def get_regression_params() -> dict:
    
    return {
        "linear_regression": {
            "model__fit_intercept": [True, False]
        },

        "decision_tree": {
            "model__max_depth": [None, 5, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        },

        "random_forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        },

        "knn": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        },

        "svr": {
            "model__C": [0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"],
            "model__epsilon": [0.01, 0.1, 0.2, 0.5],
            "model__gamma": ["scale", "auto"]
        }
    }
    
def get_param_grid(task: str,model_name: str) -> dict|list[dict] :

    if task == "classification":
        params = get_classification_params()

    elif task == "regression":
        params = get_regression_params()

    else:
        raise ValueError(f"Unsupported task: {task}")

    if model_name not in params:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return params[model_name]