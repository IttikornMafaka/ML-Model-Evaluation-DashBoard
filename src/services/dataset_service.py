from pathlib import Path
from uuid import uuid4 , UUID 
from typing import BinaryIO
import shutil
import pandas as pd
from src.data.loader import DataLoader
from src.schemas.dataset import DatasetUploadResponse
from src.data.inspector import DataInspector
from src.schemas.inspection import InspectionReport


DATASET_DIR = Path("artifacts/datasets")

MAX_FILE_SIZE = 10 * 1024 * 1024

def upload_dataset(file_name:str,file:BinaryIO) -> DatasetUploadResponse :
    if Path(file_name).suffix.lower() != ".csv" :
        raise ValueError("Only CSV files are supported")
    
    # สร้าง Dataset ID
    dataset_id = str(uuid4())
    
    # สร้าง Directory
    dataset_path = DATASET_DIR / dataset_id 
    
    dataset_path.mkdir(parents=True,exist_ok=False)
    
    file_path = dataset_path / "dataset.csv"
    
    try :
        total_size = 0
        with file_path.open("wb") as output :
            while chunk := file.read(1024*1024) :
                total_size += len(chunk)
                
                if total_size > MAX_FILE_SIZE :
                    raise ValueError("File size exceeds 10 MB")
                
                output.write(chunk)
                
        loader = DataLoader()
        dataframe = loader.load(str(file_path))
        
        response = DatasetUploadResponse(dataset_id=dataset_id,file_name=file_name,total_rows=dataframe.shape[0],total_columns=dataframe.shape[1],column_names=dataframe.columns.tolist())
        metadata_path = dataset_path / "metadata.json"
        metadata_path.write_text(response.model_dump_json(indent=2),encoding="utf-8")
        return response
    
    except Exception :
        shutil.rmtree(dataset_path,ignore_errors=True)
        raise 
    
def get_dataset_path(dataset_id: str) -> Path:
    
    # ตรวจสอบรูปแบบ Dataset ID
    dataset_id = str(UUID(dataset_id))

    # กำหนดตำแหน่งไฟล์
    file_path = DATASET_DIR / dataset_id / "dataset.csv"

    # ตรวจสอบว่ามีไฟล์อยู่จริง
    if not file_path.exists():
        raise FileNotFoundError("Dataset does not exist")

    if not file_path.is_file():
        raise ValueError("Dataset path is not a file")

    return file_path


def load_dataset(dataset_id:str) -> pd.DataFrame :
    file_path = get_dataset_path(dataset_id)
    loader = DataLoader()
    dataframe = loader.load(str(file_path))
    return dataframe

def get_dataset_metadata(dataset_id:str) -> DatasetUploadResponse :
    dataset_id = str(UUID(dataset_id))
    metadata_path = (DATASET_DIR / dataset_id / "metadata.json")
    if not metadata_path.is_file() :
        raise ValueError("Dataset metadata does not exist")
    
    json_data =metadata_path.read_text(encoding="utf-8")
    
    return DatasetUploadResponse.model_validate_json(json_data)

def inspect_dataset(dataset_id: str) -> InspectionReport:
    # โหลด Dataset จาก ID
    dataframe = load_dataset(dataset_id)

    # สร้าง DataInspector Object
    inspector = DataInspector(dataframe)

    # ตรวจสอบคุณภาพข้อมูล
    raw_report = inspector.inspect()

    # ตรวจสอบโครงสร้าง Report
    report = InspectionReport.model_validate(raw_report)

    return report

