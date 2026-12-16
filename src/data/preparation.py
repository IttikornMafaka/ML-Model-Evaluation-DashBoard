# Data Prepartion
import pandas as pd
from typing import Literal
import numpy as np 
from sklearn.model_selection import train_test_split

def select_target(dataframe:pd.DataFrame) -> str :
    # แสดงชื่อ Column ทั้งหมด
    columns = dataframe.columns.tolist()
    
    while True :
        print("Avaliable Columns")
        for column in columns :
            print(column)
        target = input("Select Target Column : ").strip()
        if target in column :
            return target
        print("Invalid column. Please try again.")
        
def select_task() -> Literal["Classification","Regression"] :
    while True :
        print("\nAvailable Tasks:")
        print("1. Classification")
        print("2. Regression")
        choose_task = input("Choose Tasks : Classification / Regression :").lower().strip()
        if choose_task == 'classification' or '1' :
            return "Classification"
        elif choose_task == 'regression' or '2' :
            return "Regression"
        else : 
            print("Invalid task. Please try again.")
            
def validate_target(dataframe:pd.DataFrame,target:str,task:Literal["Classification","Regression"]) -> None :
    # ตรวจสอบว่ามี Column อยู่จริง
    if target not in dataframe.columns : 
        raise ValueError("Target column does not exist")
    target_data = dataframe[target]
    
    # ตรวจสอบ Missing Values
    if target_data.isnull.sum().any() :
        raise ValueError("Target contains missing values")
    
    # ตรวจสอบจำนวน Unique Values
    if target_data.nunique() < 2 :
        raise ValueError("Target must contain at least 2 unique values")
    
    # ตรวจสอบประเภทข้อมูลสำหรับ Regression
    if task == "Regression" :
        if not pd.api.types.is_numeric_dtype(target_data) : 
            raise ValueError("Regression requires a numerical target")
        
    # ตรวจสอบ Infinite Values
    if pd.api.types.is_numeric_dtype(target_data): # ตรวจสอบ Numerical Data
        if np.isinf(target_data).any():
            raise ValueError("Target contains infinite values")
        
# แยก Dataset ออกเป็น 2 ส่วน ก่อนนำไปแบ่ง Training และ Testing Data
def split_features_target(dataframe:pd.DataFrame,target:str) -> tuple[pd.DataFrame,pd.Series] :
    x = dataframe.drop(columns=[target])
    y = dataframe[target]
    return x , y 


def split_dataset(x:pd.DataFrame,y:pd.Series,task:Literal["Classification","Regression"],test_size:float,random_state = 42)  -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series] :
    while True :
        try : 
            test_size = float(input("Test size (0.1 - 0.4) : "))
            if 0.1 <= test_size <= 0.4 :
                break
            print("Test size must be between 0.1 and 0.4")
        except ValueError :     
            print("Please enter a valid number")
    
    # stratify=y ช่วยรักษาสัดส่วนของแต่ละ Class ให้ใกล้เคียงกับ Dataset ต้นฉบับ
    if task == "Classification" :
        stratify = y 
    else :
        stratify = None 
    X_train , X_test , y_train , y_test = train_test_split(x,y,test_size=test_size,random_state=random_state,stratify=stratify)
    return X_train ,X_test ,y_train,y_test 