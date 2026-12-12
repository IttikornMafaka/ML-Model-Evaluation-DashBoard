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
        return self.dataframe.dtypes.astype(str).to_dict()
        
    def get_missing_value(self) -> dict : 
        return self.dataframe.isnull().sum().to_dict()
    
    def get_unique_value(self) -> dict  :
        return self.dataframe.nunique().to_dict() # nunique นับจำนวนค่าที่ไม่ซ้ำกัน
    
    
    def get_missing_value_percentage(self) -> dict : 
        missing_count = self.dataframe.isnull().sum()
        total_row = self.dataframe.shape[0]
        percentage = missing_count / total_row * 100 
        return percentage.round(2).to_dict() # .round(2) ปัดเศษตัวเลข
    
    def get_numerical_columns(self) -> list :
        return self.dataframe.select_dtypes(include="number").columns.tolist() # .select_dtypes() เพื่อเลือกเฉพาะประเภทข้อมูลที่ต้องการ
        
    def get_catagorical_columns(self) -> list : 
        return self.dataframe.select_dtypes(include=["object","string","category","bool"]).columns.tolist()
    
    def get_descriprive_statistics(self) -> dict :
        numerical = self.dataframe.select_dtypes(include="number")
        min_value = numerical.min()
        max_value = numerical.max()
        mean_value = numerical.mean()
        median_value = numerical.median()
        std_value = numerical.std()
        return {
            "min_value" : min_value.to_dict() ,
            "max_value" : max_value.to_dict() ,
            "mean_value" : mean_value.to_dict() ,
            "median_value": median_value.to_dict() ,
            "std_value": std_value.to_dict()
        } 
        
    def get_outliers(self) -> dict :
        numerical = self.dataframe.select_dtypes(include="number")
        q1 = numerical.quantile(0.25)
        q3 = numerical.quantile(0.75)
        iqr = q3-q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr 
        outlier = ((numerical < lower_bound) | (numerical > upper_bound ))
        return outlier.sum().to_dict()
         
    def get_duplicate(self) -> int :
        return int(self.dataframe.duplicated().sum())
    
        
        
    def inspect(self) -> dict :
        return {
        "overview": self.get_overview(),
        "data_types": self.get_data_type(),
        "missing_values": self.get_missing_value(),
        "missing_percentage": self.get_missing_value_percentage(),
        "unique_values": self.get_unique_value(),
        "numerical_columns": self.get_numerical_columns(),
        "categorical_columns": self.get_catagorical_columns(),
        "descriptive_statistics": self.get_descriptive_statistics(),
        "outliers": self.get_outliers(),
        "duplicate_rows": self.get_duplicate()
        }
        
    