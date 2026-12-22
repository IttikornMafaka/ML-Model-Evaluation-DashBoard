from uuid import UUID
from fastapi import APIRouter, HTTPException

from src.schemas.experiment_request import ExperimentCreateRequest,ExperimentCreateResponse

from src.schemas.suggestion import SuggestionReport
from src.schemas.approval import ApprovalReport
from src.schemas.approval_request import ApprovalRequest
from src.schemas.benchmark import BenchmarkReport

from src.services.experiment_service import initialize_experiment,generate_experiment_suggestions,approve_experiment_suggestions,run_experiment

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
        raise HTTPException(
            status_code=404,
            detail=str(e)
        ) from e

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e