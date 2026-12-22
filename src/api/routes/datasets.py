from uuid import UUID
from fastapi import APIRouter,UploadFile,File,HTTPException
from src.schemas.dataset import DatasetUploadResponse
from src.schemas.inspection import InspectionReport
from src.services.dataset_service import upload_dataset,get_dataset_metadata,inspect_dataset


router = APIRouter(prefix="/datasets",tags=["Datasets"])

@router.post("/upload",response_model=DatasetUploadResponse,status_code=201)
def upload_dataset_endpoint(file: UploadFile = File(...)) -> DatasetUploadResponse:

    try:

        return upload_dataset(
            file_name=file.filename or "",
            file=file.file
            )

    except ValueError as e:
        raise HTTPException(status_code=400,detail=str(e)) from e
    
    
@router.get("/{dataset_id}",response_model=DatasetUploadResponse)
def get_dataset_endpoint(dataset_id: UUID) -> DatasetUploadResponse:

    try:

        return get_dataset_metadata(
            str(dataset_id)
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404,detail=str(e)) from e
    
    
@router.get("/{dataset_id}/inspection",response_model=InspectionReport)
def inspect_dataset_endpoint(dataset_id: UUID) -> InspectionReport:

    try:

        return inspect_dataset(
            str(dataset_id)
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404,detail=str(e)) from e