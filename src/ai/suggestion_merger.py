import pandas as pd

from src.schemas.suggestion import DataSuggestion

from src.data.preprocessor import IMPUTATION_METHODS,ENCODING_METHODS,SCALING_METHODS,SUPPORTED_METHODS,NUMERICAL_METHODS,CATEGORICAL_METHODS

def get_method_group(method: str) -> str:
    
    if method in IMPUTATION_METHODS:
        return "imputation"

    elif method in ENCODING_METHODS:
        return "encoding"

    elif method in SCALING_METHODS:
        return "scaling"

    elif method == "drop_column":
        return "drop"

    else:
        raise ValueError(f"Unsupported method: {method}")
    
def is_valid_suggestion(suggestion: DataSuggestion,x_train: pd.DataFrame) -> bool:

    column = suggestion.column
    method = suggestion.method

    # ตรวจสอบ Column
    if column is None or column not in x_train.columns:
        return False

    # ตรวจสอบ Method
    if method not in SUPPORTED_METHODS:
        return False

    # ตรวจสอบ Data Type
    is_numeric = pd.api.types.is_numeric_dtype(x_train[column])

    # ตรวจสอบ Numerical Methods
    if method in NUMERICAL_METHODS and not is_numeric:
        return False

    # ตรวจสอบ Categorical Methods
    if method in CATEGORICAL_METHODS and is_numeric:
        return False

    return True

def merge_suggestions(x_train: pd.DataFrame,ai_suggestions: list[DataSuggestion],rule_suggestions: list[DataSuggestion]) -> list[DataSuggestion]:

    # Dictionary สำหรับเก็บคำแนะนำ
    # Key = Column และ Method Group
    merged: dict[tuple[str, str], DataSuggestion] = {}

    # เก็บ Column ที่ Rule แนะนำให้ Drop
    drop_columns: set[str] = set()

    # =====================================================
    # 1. Collect Rule-Based Suggestions
    # =====================================================

    for suggestion in rule_suggestions:

        if not is_valid_suggestion(suggestion, x_train):
            continue

        column = suggestion.column
        method = suggestion.method

        if column is None:
            continue

        group = get_method_group(method)

        key = (column, group)

        merged[key] = suggestion

        if method == "drop_column":
            drop_columns.add(column)

    # =====================================================
    # 2. Collect AI Suggestions
    # =====================================================

    for suggestion in ai_suggestions:

        if not is_valid_suggestion(suggestion, x_train):
            continue

        column = suggestion.column
        method = suggestion.method

        if column is None:
            continue

        # ข้าม Column ที่ Rule เสนอให้ Drop
        if column in drop_columns:
            continue

        group = get_method_group(method)

        key = (column, group)

        # ป้องกัน AI เสนอ Drop ขัดแย้งกับวิธีที่มีอยู่
        if method == "drop_column":

            has_other_operations = any(
                existing_column == column
                and existing_group != "drop"
                for existing_column, existing_group in merged
            )

            if has_other_operations:
                continue

            drop_columns.add(column)

        # AI สามารถแทนที่ Rule ภายใน Method Group เดียวกัน
        merged[key] = suggestion

    # =====================================================
    # 3. Remove Conflicting Operations
    # =====================================================

    final_suggestions = []

    for (column, group), suggestion in merged.items():

        if column in drop_columns and group != "drop":
            continue

        final_suggestions.append(suggestion)

    return final_suggestions