# Check Data Quality
import pandas as pd 

class DataInspector : 
    # ใช้ __init__ = เพราะเราต้องเรียกใช้งาน Dataset เดิมหลายครั้ง จึงเก็บ DataFrame ไว้ใน Object ตั้งแต่แรก
    def __init__(self,dataframe : pd.DataFrame) : 
        self.dataframe = dataframe 
    # คืนค่า Dict เพราะ Data Inspector มีหน้าที่สร้างผลการวิเคราะห์ส่งกลับมาให้ส่วนอื่นใช้งาน
    def get_overview(self) -> dict : 
        return {
            "total_rows" : self.dataframe.shape[0] , 
            "total_columns" : self.dataframe.shape[1] ,
            "Dataframe shape " : self.dataframe.shape 
        }
        
    def get_data_type(self) -> dict  :
        return {
            "Data Type " : self.dataframe.dtypes.astype(str).to_dict() # astype() คือ Method ของ Pandas ที่ใช้สำหรับ แปลงประเภทข้อมูล (Data Type Conversion)
        }
        
    def get_missing_value(self) -> dict : 
        return self.dataframe.isnull().sum().to_dict()

    
    def get_duplicate(self) -> int :
        return int(self.dataframe.duplicated().sum())
        
    def inspect(self) -> dict :
        return {
            "Overview" : self.get_overview() ,
            "Data_type" : self.get_data_type() ,
            "Missing_Values" : self.get_missing_value() ,
            "Duplicate_rows" : self.get_duplicate()
        }
        
    