import joblib
from pydantic import BaseModel
from pathlib import Path
from sklearn.pipeline import Pipeline

def save_model(pipeline:Pipeline,file_path:Path) -> Path :
    path = Path(file_path)
    # สร้าง Directory
    path.parent.mkdir(parents=True,exist_ok=True)
    
    joblib.dump(pipeline,path)
    return path 


def load_model(file_path:str) -> Pipeline :
    path = Path(file_path)
    
    if not path.exists() :
        raise ValueError("Model file does not exist")
    
    if not path.is_file() :
        raise ValueError("Path is not a file")
    
    if path.suffix.lower() != ".joblib" :
        raise ValueError("Only .joblib files are supported")
    
    # โหลด Model
    pipeline = joblib.load(path)
    
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Loaded object is not a Pipeline")
    
    
    return pipeline


def save_report(report:BaseModel,file_path:str) -> Path  :
    path = Path(file_path)
    
    if path.suffix.lower() != ".json" :
        raise ValueError("Only JSON files are supported")
    
    # สร้าง Directory
    path.parent.mkdir(parents=True,exist_ok=True) 
       
    # แปลง Pydantic Object เป็น JSON
    json_data = report.model_dump_json(indent=2)
    
    # เขียน JSON ลงไฟล์
    path.write_text(json_data,encoding="utf-8")
    
    return path 


def load_report(file_path:str,schema:type[BaseModel]) -> BaseModel :
    path = Path(file_path)
    
    if not path.exists() :
        raise ValueError("Model file does not exist")
    
    if not path.is_file():
        raise ValueError("Path is not a file")
    
    if path.suffix.lower() != ".json":
        raise ValueError("Only JSON files are supported")
    
    json_data =path.read_text(encoding="utf8")
    report = schema.model_validate_json(json_data)
    return report 