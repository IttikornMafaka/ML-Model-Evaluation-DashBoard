import pandas as pd 
from src.schemas.approval import SuggestionDecision
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

"""
มีหน้าที่รับคำแนะนำจาก AI ที่ผู้ใช้อนุมัติแล้ว และนำมาสร้าง Preprocessing Pipeline แบบ Dynamic ซึ่งหมายความว่า
แต่ละ Dataset สามารถมีขั้นตอน Preprocessing ที่แตกต่างกันได้ตามปัญหาของข้อมูล
ไม่ได้กำหนดตายตัวว่าทุก Dataset ต้องเติม Missing Values ด้วย Mean หรือต้องใช้ StandardScaler เสมอ 
แต่จะเลือกตามการตัดสินใจของผู้ใช้
"""



IMPUTATION_METHODS = {
    "mean_imputation",
    "median_imputation",
    "mode_imputation"
}

ENCODING_METHODS = {
    "one_hot_encoding",
    "ordinal_encoding"
}

SCALING_METHODS = {
    "standard_scaler",
    "minmax_scaler"
}

NUMERICAL_METHODS = {
    "mean_imputation",
    "median_imputation"
} | SCALING_METHODS

CATEGORICAL_METHODS = ENCODING_METHODS

GENERAL_METHODS = {
    "mode_imputation"
}

SUPPORTED_METHODS = (
    IMPUTATION_METHODS
    | ENCODING_METHODS
    | SCALING_METHODS
)

# ตรวจสอบความถูกต้องของคำสั่ง Preprocessing ที่ผู้ใช้อนุมัติแล้ว ก่อนนำไปจัดการ Dataset จริง
def validate_operation(x_train:pd.DataFrame,approve_suggestion:list[SuggestionDecision]) -> None : 
    for decision in approve_suggestion :
        column = decision.suggestion.column
        method = decision.selected_method
        
        # ตรวจ column 
        if column not in x_train.columns : 
            raise ValueError(f"Invalid feature column: {column}")
        
        # ตรวจ Method 
        if method not in SUPPORTED_METHODS : 
            raise ValueError(f"Unsupported method: {method}")
        
        # ตรวจ Numerical Data  มั้ย 
        is_numeric = pd.api.types.is_numeric_dtype(x_train[column]) # ตรวจสอบว่าข้อมูลในคอลัมน์นั้นมี Data Type เป็นตัวเลขหรือไม่ โดยคืนค่าเป็น Boolean
        
        # ตรวจสอบ Numerical Methods
        if method in NUMERICAL_METHODS : 
            if not is_numeric : 
                raise ValueError(f"{method} requires numerical column: {column}")
            
        # ตรวจสอบ Categorical Methods
        if method in CATEGORICAL_METHODS : 
            if is_numeric :
                raise ValueError(f"{method} requires categorical column: {column}")
            
        for decision in approve_suggestion :
            if decision.decision not in ["approved","modified"] :
                raise ValueError("Suggestion is not approved")
            column = decision.suggestion.column
            method = decision.selected_method
            
            
# สร้าง Transformer ที่ใช้จัดการ Missing Values ตาม Method ที่ผู้ใช้อนุมัติ
# imputer : คือเครื่องมือที่ใช้เติมค่าที่หายไป (Missing Values) ใน Dataset โดยกระบวนการเติมค่าที่หายไป
def build_imputer(method:str) -> SimpleImputer : 
    if method == "mean_imputation" :
        return SimpleImputer(strategy="mean")
    elif method == "median_imputation" :
        return SimpleImputer(strategy="median")
    elif method == "mode_imputation" :
        return SimpleImputer(strategy="most_frequent")
    else : 
        raise ValueError(f"Unsupported imputation method: {method}")
    

# สร้าง Transformer ที่ใช้แปลง Categorical Data ให้เป็นตัวเลขก่อนนำไป Train Model
# OrdinalEncoder -> catagory to number 

def build_encoder(method:str) -> OneHotEncoder | OrdinalEncoder :
    if method == "one_hot_encoding" :
        return OneHotEncoder(handle_unknown="ignore")
    elif method == "ordinal_encoding" :
        return OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
    else : 
        raise ValueError(f"Unsupported encoding method: {method}")
    
# สร้าง Transformer ที่ใช้ปรับขนาดข้อมูล Numerical Data ให้อยู่ในสเกลที่เหมาะสม
def build_scaler(method:str)-> StandardScaler | MinMaxScaler :
    if method == "standard_scaler" :
        return StandardScaler()
    elif method == "minmax_scaler" :
        return MinMaxScaler()
    else :
        raise ValueError(f"Unsupported scaling method: {method}")
    
# นำ Transformer ทั้งหมดมาประกอบกันด้วย Pipeline และ ColumnTransformer
def build_preprocessor(x_train:pd.DataFrame,approve_suggestion:list[SuggestionDecision]) -> ColumnTransformer :
    validate_operation(x_train,approve_suggestion)
    column_operations:dict[str,list[str]] = {} # Dictionary สำหรับรวบรวม Method ตามคอลัมน์
    transformers = [] # List สำหรับเก็บ Pipeline ของแต่ละคอลัมน์
    
    # จัดกลุ่ม Method ตาม Column
    for decision in approve_suggestion:
        column = decision.suggestion.column
        method = decision.selected_method
        if column not in column_operations:
            column_operations[column] = []

        column_operations[column].append(method)
        
    # สร้าง Pipeline ของแต่ละ Column
    for column, methods in column_operations.items():

        steps = []

        # Step 1: Imputation
        for method in methods:
            if method in IMPUTATION_METHODS:
                steps.append(
                    ("imputer", build_imputer(method))
                )

        # Step 2: Encoding
        for method in methods:
            if method in ENCODING_METHODS:
                steps.append(
                    ("encoder", build_encoder(method))
                )

        # Step 3: Scaling
        for method in methods:
            if method in SCALING_METHODS:
                steps.append(
                    ("scaler", build_scaler(method))
                )

        # ตรวจสอบ Method ที่ซ้ำหรือขัดแย้งกัน
        step_names = [name for name, transformer in steps]

        if len(step_names) != len(set(step_names)):
            raise ValueError(
                f"Conflicting methods for column: {column}"
            )

        # สร้าง Pipeline ของ Column
        pipeline = Pipeline(steps=steps)

        # เพิ่ม Pipeline เข้าไปใน Transformers
        transformers.append(
            (
                f"column_{len(transformers)}",
                pipeline,
                [column]
            )
        )

    # รวม Pipeline ของทุก Column
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough"
    )

    return preprocessor