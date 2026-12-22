import pandas as pd  
from pathlib import Path 

class DataLoader : 
    # Validate File  กระบวนการตรวจสอบความถูกต้องของไฟล์ก่อนนำเข้าสู่ระบบ
    def validate_file(self,file_path:str) -> None :
        path = Path(file_path)
        # ตรวจสอบว่ามีไฟล์อยู่จริง
        if not path.exists() : 
            raise FileNotFoundError("File does not exist") 
        # ตรวจสอบว่าเป็นไฟล์นั้นมั้ย
        if not path.is_file() :
            raise ValueError("Path is not a file")  
        # ตรวจสอบว่านามสกุล .csv มั้ย
        if path.suffix.lower() != ".csv" : 
            raise ValueError("Only CSV files are supported")
    
    def load_csv(self,file_path:str)-> pd.DataFrame : 
        try : 
            dataframe = pd.read_csv(file_path)
            return dataframe
        except pd.errors.EmptyDataError as e : 
            raise ValueError("Empty Data") from e 
        except pd.errors.ParserError as e : 
            raise ValueError("Parser Error") from e 
        except UnicodeDecodeError as  e :
            raise ValueError("Invalid Fine Encoding") from e 
        
    # ตรวจสอบโครงสร้างขั้นต่ำของข้อมูล
    def validation_dataset(self,dataframe : pd.DataFrame) -> None :
        if dataframe.empty : 
            raise ValueError("Dataframe is empty")
        if dataframe.shape[0] < 2 :
            raise ValueError("Insufficient rows")
        if dataframe.shape[1] < 2 :
            raise ValueError("Insufficient columns")
    
    def load(self,file_path:str) -> pd.DataFrame : 
        self.validate_file(file_path)
        dataframe = self.load_csv(file_path)
        self.validation_dataset(dataframe)
        return dataframe