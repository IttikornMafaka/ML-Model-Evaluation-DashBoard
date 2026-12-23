import pandas as pd
from sklearn.pipeline import Pipeline
from src.schemas.prediction import PredictionRequest
from time import perf_counter
from src.models.persistence import load_model
from src.models.persistence import load_report
from src.schemas.experiment import ExperimentMetadata
from src.schemas.prediction import PredictionRequest,PredictionResponse
from src.services.experiment_service import get_experiment_path,get_experiment_model_path

def validate_prediction_input(pipeline: Pipeline,request: PredictionRequest) -> pd.DataFrame:
    # 1. Get original training features
    expected_columns = pipeline.feature_names_in_.tolist()

    expected_set = set(expected_columns)

    # 2. Validate each record
    for index, record in enumerate(request.records):

        input_columns = set(record.keys())

        # 3. Check missing columns
        missing_columns = expected_set - input_columns

        if missing_columns:
            raise ValueError(
                f"Record {index}: Missing columns: "
                f"{sorted(missing_columns)}"
            )

        # 4. Check unexpected columns
        unexpected_columns = input_columns - expected_set

        if unexpected_columns:
            raise ValueError(
                f"Record {index}: Unexpected columns: "
                f"{sorted(unexpected_columns)}"
            )

    # 5. Convert records into DataFrame
    dataframe = pd.DataFrame(request.records)

    # 6. Reorder columns
    dataframe = dataframe[expected_columns]

    return dataframe


def predict(experiment_id: str,request: PredictionRequest) -> PredictionResponse:

    # 1. Get experiment directory
    experiment_path = get_experiment_path(experiment_id)

    # 2. Load experiment metadata
    metadata = load_report(
        str(experiment_path / "metadata.json"),
        ExperimentMetadata
    )

    # 3. Load trained pipeline
    model_path = get_experiment_model_path(experiment_id)

    pipeline = load_model(str(model_path))

    # 4. Validate prediction input
    dataframe = validate_prediction_input(
        pipeline,
        request
    )

    # 5. Make prediction
    start_time = perf_counter()

    predictions = pipeline.predict(dataframe)

    prediction_time = perf_counter() - start_time

    # 6. Convert NumPy array to Python list
    prediction_list = predictions.tolist()

    # 7. Create prediction response
    return PredictionResponse(
        experiment_id=experiment_id,
        model_name=metadata.best_model,
        task=metadata.task,
        total_predictions=len(prediction_list),
        predictions=prediction_list,
        prediction_time=prediction_time
    )