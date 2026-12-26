import pandas as pd

from src.schemas.suggestion import DataSuggestion


def generate_rule_suggestions(x_train: pd.DataFrame,missing_threshold: float = 0.7,max_categories: int = 30) -> list[DataSuggestion]:

    suggestions = []

    if x_train.empty:
        raise ValueError("Training dataset is empty")

    if not 0 < missing_threshold <= 1:
        raise ValueError("Invalid missing threshold")

    if max_categories < 1:
        raise ValueError("Invalid maximum categories")

    # ตรวจสอบทุก Feature ใน Training Dataset
    for column in x_train.columns:

        series = x_train[column]

        # ตรวจสอบ Data Type
        is_numeric = pd.api.types.is_numeric_dtype(series)

        # ตรวจสอบ Missing Values
        missing_count = int(series.isnull().sum())

        missing_ratio = float(
            series.isnull().mean()
        )

        # ตรวจสอบจำนวนค่าที่ไม่ซ้ำกัน
        unique_count = int(
            series.nunique()
        )


        # 1. High Missing Values


        if missing_ratio >= missing_threshold:

            suggestions.append(
                DataSuggestion(
                    column=column,

                    issue_type="missing_values",

                    severity="high",

                    description=(
                        f"{column} contains a high proportion "
                        f"of missing values."
                    ),

                    evidence=(
                        f"Missing values: {missing_count}, "
                        f"Missing percentage: "
                        f"{missing_ratio * 100:.2f}%"
                    ),

                    recommendation=(
                        "Consider removing this feature "
                        "after reviewing its importance."
                    ),

                    method="drop_column",

                    reason=(
                        "A high proportion of missing values "
                        "may reduce the reliability of imputation."
                    )
                )
            )

            continue


        # 2. Constant Feature


        if unique_count == 1 and missing_count == 0:

            suggestions.append(
                DataSuggestion(
                    column=column,

                    issue_type="constant_feature",

                    severity="medium",

                    description=(
                        f"{column} contains only one unique value."
                    ),

                    evidence=(
                        f"Unique values: {unique_count}"
                    ),

                    recommendation=(
                        "Consider removing this feature."
                    ),

                    method="drop_column",

                    reason=(
                        "A constant feature provides no variation "
                        "for model training."
                    )
                )
            )

            continue
        
        # 3. High Cardinality Categorical Feature

        if not is_numeric and unique_count > max_categories:

            suggestions.append(
                DataSuggestion(
                    column=column,

                    issue_type="high_cardinality",

                    severity="medium",

                    description=(
                        f"{column} contains many unique categories."
                    ),

                    evidence=(
                        f"Unique values: {unique_count}, "
                        f"Category threshold: {max_categories}"
                    ),

                    recommendation=(
                        "Review feature importance before "
                        "considering removal."
                    ),

                    method="drop_column",

                    reason=(
                        "One-hot encoding may create too many "
                        "features. Review whether this column "
                        "contains useful predictive information."
                    )
                )
            )

            continue

        # 4. Missing Values

        if missing_count > 0:

            if is_numeric:
                method = "median_imputation"
            else:
                method = "mode_imputation"

            suggestions.append(
                DataSuggestion(
                    column=column,

                    issue_type="missing_values",

                    severity="medium",

                    description=(
                        f"{column} contains missing values."
                    ),

                    evidence=(
                        f"Missing count: {missing_count}, "
                        f"Missing percentage: "
                        f"{missing_ratio * 100:.2f}%"
                    ),

                    recommendation=(
                        f"Apply {method} to {column}."
                    ),

                    method=method,

                    reason=(
                        "Median imputation is robust to extreme "
                        "values in numerical features."
                        if is_numeric
                        else
                        "Mode imputation preserves existing "
                        "categorical values."
                    )
                )
            )

        # 5. Categorical Encoding

        if not is_numeric:

            suggestions.append(
                DataSuggestion(
                    column=column,

                    issue_type="encoding",

                    severity="medium",

                    description=(
                        f"{column} contains categorical data."
                    ),

                    evidence=(
                        f"Data type: {series.dtype}, "
                        f"Unique values: {unique_count}"
                    ),

                    recommendation=(
                        "Apply one-hot encoding."
                    ),

                    method="one_hot_encoding",

                    reason=(
                        "One-hot encoding converts categories "
                        "into numerical features without "
                        "introducing an artificial order."
                    )
                )
            )

    return suggestions