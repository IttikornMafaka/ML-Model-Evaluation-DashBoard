from uuid import UUID
from fastapi import APIRouter, HTTPException
from src.schemas.prediction import PredictionRequest , PredictionResponse
from src.schemas.experiment_request import ExperimentCreateRequest,ExperimentCreateResponse , ExperimentComparisonRequest
from src.schemas.experiment import ExperimentMetadata , ExperimentDetailResponse 
from src.services.experiment_service import get_experiment_history , get_experiment_detail , compare_experiment_results , get_experiment_model_path
from src.schemas.suggestion import SuggestionReport
from src.schemas.approval import ApprovalReport
from src.schemas.approval_request import ApprovalRequest
from src.schemas.benchmark import BenchmarkReport
from src.services.prediction_service import predict
from fastapi.responses import FileResponse
from src.services.experiment_service import initialize_experiment,generate_experiment_suggestions,approve_experiment_suggestions,run_experiment
import traceback
from src.schemas.feature_coverage import PreprocessingPreview
from src.services.experiment_service import preview_preprocessing
from src.schemas.tuning import TuningRequest,TuningResponse
from src.services.experiment_service import tune_experiment

router = APIRouter(prefix="/experiments",tags=["Experiments"])

@router.post("",response_model=ExperimentCreateResponse,status_code=201)
def create_experiment_endpoint(request: ExperimentCreateRequest) -> ExperimentCreateResponse:
    try:
        return initialize_experiment(request)

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
@router.post("/{experiment_id}/suggestions",response_model=SuggestionReport)
def generate_suggestions_endpoint(experiment_id: UUID) -> SuggestionReport:

    try:
        return generate_experiment_suggestions(
            str(experiment_id)
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
# Preprocessing Preview

@router.post("/{experiment_id}/preprocessing/preview",response_model=PreprocessingPreview)
def preview_preprocessing_endpoint(experiment_id: UUID,request: ApprovalRequest) -> PreprocessingPreview:

    try:

        return preview_preprocessing(experiment_id=str(experiment_id),request=request)

    except FileNotFoundError as e:

        raise HTTPException(status_code=404,detail=str(e)) from e

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
@router.post("/{experiment_id}/approval",response_model=ApprovalReport)
def approve_suggestions_endpoint(experiment_id: UUID,request: ApprovalRequest) -> ApprovalReport:
    try:
        return approve_experiment_suggestions(
            str(experiment_id),
            request
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
        
@router.post("/{experiment_id}/run",response_model=BenchmarkReport)
def run_experiment_endpoint(experiment_id: UUID) -> BenchmarkReport:

    try:
        return run_experiment(
            str(experiment_id)
        )

    except FileNotFoundError as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
@router.post("/{experiment_id}/tune",response_model=TuningResponse,status_code=201)
def tune_experiment_endpoint(experiment_id: UUID,request: TuningRequest) -> TuningResponse:

    try:

        return tune_experiment(
            experiment_id=str(experiment_id),
            request=request
        )

    except FileNotFoundError as e:

        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
@router.get("",response_model=list[ExperimentMetadata])
def list_experiments_endpoint() -> list[ExperimentMetadata]:

    return get_experiment_history()


@router.get("/{experiment_id}",response_model=ExperimentDetailResponse)
def get_experiment_detail_endpoint(experiment_id: UUID) -> ExperimentDetailResponse:

    try:
        return get_experiment_detail(str(experiment_id))

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail="Experiment or report not found"
        ) from e
        
@router.post("/compare",response_model=list[dict])
def compare_experiments_endpoint(request: ExperimentComparisonRequest) -> list[dict]:
    try:
        return compare_experiment_results(request)

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail="Experiment or report not found"
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e
        
@router.get("/{experiment_id}/model")
def download_model_endpoint(experiment_id: UUID) -> FileResponse:

    try:
        model_path = get_experiment_model_path(
            str(experiment_id)
        )

        return FileResponse(
            path=model_path,
            media_type="application/octet-stream",
            filename=f"{experiment_id}_best_model.joblib"
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e
        
        
@router.post("/{experiment_id}/predict",response_model=PredictionResponse)
def predict_endpoint(experiment_id: UUID,request: PredictionRequest) -> PredictionResponse:

    try:
        return predict(
            experiment_id=str(experiment_id),
            request=request
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e