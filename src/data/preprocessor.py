import pandas as pd 
from src.schemas.approval import SuggestionDecision
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from src.schemas.approval_request import ManualOperation

"""
มีหน้าที่รับคำแนะนำจาก AI ที่ผู้ใช้อนุมัติแล้ว และนำมาสร้าง Preprocessing Pipeline แบบ Dynamic ซึ่งหมายความว่า
แต่ละ Dataset สามารถมีขั้นตอน Preprocessing ที่แตกต่างกันได้ตามปัญหาของข้อมูล
ไม่ได้กำหนดตายตัวว่าทุก Dataset ต้องเติม Missing Values ด้วย Mean หรือต้องใช้ StandardScaler เสมอ 
แต่จะเลือกตามการตัดสินใจของผู้ใช้
"""


# 1. Supported Methods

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
    "mode_imputation",
    "drop_column"
}

SUPPORTED_METHODS = (
    NUMERICAL_METHODS
    | CATEGORICAL_METHODS
    | GENERAL_METHODS
)


# 2. Validate Method

# ตรวจสอบ Column, Method และ Data Type
# ใช้ร่วมกันทั้ง AI Suggestions และ Manual Operations

def validate_method(x_train: pd.DataFrame,column: str | None,method: str | None) -> None:

    # ตรวจสอบ Column
    if column is None or column not in x_train.columns:
        raise ValueError(
            f"Invalid feature column: {column}"
        )

    # ตรวจสอบ Method
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported method: {method}"
        )

    # ตรวจสอบว่าเป็น Numerical Data หรือไม่
    is_numeric = pd.api.types.is_numeric_dtype(
        x_train[column]
    )

    # ตรวจสอบ Numerical Methods
    if method in NUMERICAL_METHODS and not is_numeric:
        raise ValueError(
            f"{method} requires numerical column: {column}"
        )

    # ตรวจสอบ Categorical Methods
    if method in CATEGORICAL_METHODS and is_numeric:
        raise ValueError(
            f"{method} requires categorical column: {column}"
        )


# 3. Validate AI Suggestions

def validate_operation(x_train: pd.DataFrame,approved_suggestions: list[SuggestionDecision]) -> None:

    for decision in approved_suggestions:

        # ตรวจสอบสถานะการอนุมัติ
        if decision.decision not in {"approved", "modified"}:
            raise ValueError(
                "Suggestion is not approved"
            )

        column = decision.suggestion.column
        method = decision.selected_method

        validate_method(
            x_train=x_train,
            column=column,
            method=method
        )


# 4. Validate Manual Operations

def validate_manual_operation(x_train: pd.DataFrame,operation: ManualOperation) -> None:

    validate_method(
        x_train=x_train,
        column=operation.column,
        method=operation.method
    )


# 5. Build Imputer


# สร้าง Transformer สำหรับจัดการ Missing Values

def build_imputer(method: str) -> SimpleImputer:

    if method == "mean_imputation":
        return SimpleImputer(
            strategy="mean",
            keep_empty_features=True
        )

    elif method == "median_imputation":
        return SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )

    elif method == "mode_imputation":
        return SimpleImputer(
            strategy="most_frequent",
            keep_empty_features=True
        )

    else:
        raise ValueError(
            f"Unsupported imputation method: {method}"
        )


# 6. Build Encoder

# แปลง Categorical Data ให้เป็นตัวเลข

def build_encoder(method: str) -> OneHotEncoder | OrdinalEncoder:

    if method == "one_hot_encoding":

        return OneHotEncoder(
            handle_unknown="ignore"
        )

    elif method == "ordinal_encoding":

        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

    else:
        raise ValueError(
            f"Unsupported encoding method: {method}"
        )


# 7. Build Scaler

# ปรับขนาด Numerical Data

def build_scaler(method: str) -> StandardScaler | MinMaxScaler:

    if method == "standard_scaler":
        return StandardScaler()

    elif method == "minmax_scaler":
        return MinMaxScaler()

    else:
        raise ValueError(
            f"Unsupported scaling method: {method}"
        )


# 8. Collect Operations

# รวบรวม Method จาก AI และผู้ใช้
# จัดกลุ่มตามชื่อ Column

def collect_operations(x_train: pd.DataFrame,approved_suggestions: list[SuggestionDecision],additional_operations: list[ManualOperation] | None = None) -> dict[str, list[str]]:

    column_operations: dict[str, list[str]] = {}

    # ตรวจสอบชื่อ Column ซ้ำ
    if not x_train.columns.is_unique:
        raise ValueError("Duplicate column names")

    # ตรวจสอบคำแนะนำจาก AI
    validate_operation(
        x_train=x_train,
        approved_suggestions=approved_suggestions
    )

    # รวบรวม AI Operations
    for decision in approved_suggestions:

        column = decision.suggestion.column
        method = decision.selected_method

        if column is None or method is None:
            raise ValueError(
                "Column and method are required"
            )

        if column not in column_operations:
            column_operations[column] = []

        column_operations[column].append(method)

    # รวบรวม Manual Operations
    for operation in additional_operations or []:

        validate_manual_operation(
            x_train=x_train,
            operation=operation
        )

        column = operation.column
        method = operation.method

        if column not in column_operations:
            column_operations[column] = []

        column_operations[column].append(method)

    return column_operations


# 9. Validate Conflicting Operations

# ตรวจสอบ Method ที่ซ้ำหรือขัดแย้งกัน

def validate_conflicting_operations(column_operations: dict[str, list[str]]) -> None:

    for column, methods in column_operations.items():

        # ห้าม Drop Column พร้อมกับ Method อื่น
        if "drop_column" in methods and len(methods) > 1:
            raise ValueError(
                f"Conflicting drop operation: {column}"
            )

        # ตรวจสอบ Imputation ซ้ำ
        imputation_methods = [
            method
            for method in methods
            if method in IMPUTATION_METHODS
        ]

        if len(imputation_methods) > 1:
            raise ValueError(
                f"Multiple imputation methods: {column}"
            )

        # ตรวจสอบ Encoding ซ้ำ
        encoding_methods = [
            method
            for method in methods
            if method in ENCODING_METHODS
        ]

        if len(encoding_methods) > 1:
            raise ValueError(
                f"Multiple encoding methods: {column}"
            )

        # ตรวจสอบ Scaling ซ้ำ
        scaling_methods = [
            method
            for method in methods
            if method in SCALING_METHODS
        ]

        if len(scaling_methods) > 1:
            raise ValueError(
                f"Multiple scaling methods: {column}"
            )


# 10. Validate Feature Coverage

# ตรวจสอบว่าทุก Feature พร้อมสำหรับ Training หรือยัง

def validate_feature_coverage(x_train: pd.DataFrame,column_operations: dict[str, list[str]]) -> None:

    unencoded_columns = []
    missing_columns = []
    remaining_columns = []

    for column in x_train.columns:

        methods = column_operations.get(column, [])

        # ข้าม Column ที่ผู้ใช้เลือกให้ลบ
        if "drop_column" in methods:
            continue

        remaining_columns.append(column)

        # ตรวจสอบ Data Type
        is_numeric = pd.api.types.is_numeric_dtype(
            x_train[column]
        )

        # ตรวจสอบ Encoding
        has_encoding = any(
            method in ENCODING_METHODS
            for method in methods
        )

        if not is_numeric and not has_encoding:
            unencoded_columns.append(column)

        # ตรวจสอบ Imputation
        has_imputation = any(
            method in IMPUTATION_METHODS
            for method in methods
        )

        if x_train[column].isnull().any() and not has_imputation:
            missing_columns.append(column)

    # ตรวจสอบว่ามี Feature เหลือสำหรับ Training
    if not remaining_columns:
        raise ValueError(
            "No features available for training"
        )

    errors = []

    if unencoded_columns:
        errors.append(
            f"Columns require encoding: {unencoded_columns}"
        )

    if missing_columns:
        errors.append(
            f"Columns require imputation: {missing_columns}"
        )

    if errors:
        raise ValueError(" | ".join(errors))



# 11. Build Preprocessor

def build_preprocessor(x_train: pd.DataFrame,approved_suggestions: list[SuggestionDecision],additional_operations: list[ManualOperation] | None = None) -> ColumnTransformer:

    transformers = []

    # -----------------------------------------------------
    # Step 1. Debug Input
    # -----------------------------------------------------

    print("\n========== PREPROCESSING DEBUG ==========")

    print(
        "Approved Suggestions:",
        len(approved_suggestions)
    )

    print(
        "Additional Operations:",
        len(additional_operations)
        if additional_operations is not None
        else None
    )

    print(
        "Manual Operations:",
        additional_operations
    )

    # -----------------------------------------------------
    # Step 2. Collect Operations
    # -----------------------------------------------------

    column_operations = collect_operations(
        x_train=x_train,
        approved_suggestions=approved_suggestions,
        additional_operations=additional_operations
    )

    print("\nColumn Operations:")

    for column, methods in column_operations.items():
        print(f"{column}: {methods}")

    print("=========================================\n")

    # -----------------------------------------------------
    # Step 3. Validate Conflicting Operations
    # -----------------------------------------------------

    validate_conflicting_operations(
        column_operations
    )

    # -----------------------------------------------------
    # Step 4. Validate Feature Coverage
    # -----------------------------------------------------

    validate_feature_coverage(
        x_train=x_train,
        column_operations=column_operations
    )

    # -----------------------------------------------------
    # Step 5. Build Column Pipelines
    # -----------------------------------------------------

    for column, methods in column_operations.items():

        # Drop Column
        if "drop_column" in methods:

            transformers.append(
                (
                    f"drop_{len(transformers)}",
                    "drop",
                    [column]
                )
            )

            continue

        steps = []

        # Step 1. Imputation
        for method in methods:

            if method in IMPUTATION_METHODS:

                steps.append(
                    (
                        "imputer",
                        build_imputer(method)
                    )
                )

        # Step 2. Encoding
        for method in methods:

            if method in ENCODING_METHODS:

                steps.append(
                    (
                        "encoder",
                        build_encoder(method)
                    )
                )

        # Step 3. Scaling
        for method in methods:

            if method in SCALING_METHODS:

                steps.append(
                    (
                        "scaler",
                        build_scaler(method)
                    )
                )

        # สร้าง Pipeline ของแต่ละ Column
        pipeline = Pipeline(
            steps=steps
        )

        # เพิ่ม Pipeline เข้าไปใน Transformers
        transformers.append(
            (
                f"column_{len(transformers)}",
                pipeline,
                [column]
            )
        )

    # -----------------------------------------------------
    # Step 6. Build ColumnTransformer
    # -----------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough"
    )

    return preprocessor