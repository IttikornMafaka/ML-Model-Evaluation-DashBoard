import pandas as pd

from src.schemas.feature_coverage import FeatureIssue,FeatureCoverageReport

from src.data.preprocessor import IMPUTATION_METHODS,ENCODING_METHODS

def check_feature_coverage(x_train: pd.DataFrame,column_operations: dict[str, list[str]],max_categories: int = 30) -> FeatureCoverageReport:

    issues = []
    dropped_features = []
    remaining_features = []

    if x_train.empty:
        raise ValueError("Training dataset is empty")

    if max_categories < 1:
        raise ValueError("Invalid maximum categories")

    # ตรวจสอบทุก Feature
    for column in x_train.columns:

        series = x_train[column]

        methods = column_operations.get(column, [])

        # 1. Check Dropped Features


        if "drop_column" in methods:

            dropped_features.append(column)

            continue

        remaining_features.append(column)


        # 2. Inspect Feature


        is_numeric = pd.api.types.is_numeric_dtype(
            series
        )

        missing_count = int(
            series.isnull().sum()
        )

        unique_count = int(
            series.nunique()
        )

        # 3. Check Existing Operations


        has_imputation = any(
            method in IMPUTATION_METHODS
            for method in methods
        )

        has_encoding = any(
            method in ENCODING_METHODS
            for method in methods
        )

        # 4. Check Empty Feature

        if series.isnull().all():

            issues.append(
                FeatureIssue(
                    column=column,

                    issue_type="empty_feature",

                    suggested_method="drop_column",

                    reason=(
                        f"{column} contains no observed "
                        "values for imputation."
                    )
                )
            )

            continue

        # 5. Check Missing Values

        if missing_count > 0 and not has_imputation:

            if is_numeric:
                suggested_method = "median_imputation"

            else:
                suggested_method = "mode_imputation"

            issues.append(
                FeatureIssue(
                    column=column,

                    issue_type="missing_values",

                    suggested_method=suggested_method,

                    reason=(
                        f"{column} contains "
                        f"{missing_count} missing values "
                        "without an imputation method."
                    )
                )
            )

        # 6. Check Categorical Encoding

        if not is_numeric and not has_encoding:

            if unique_count > max_categories:

                issues.append(
                    FeatureIssue(
                        column=column,

                        issue_type="high_cardinality",

                        suggested_method="one_hot_encoding",

                        reason=(
                            f"{column} contains "
                            f"{unique_count} unique categories. "
                            "Review memory usage and feature "
                            "importance before encoding."
                        )
                    )
                )

            else:

                issues.append(
                    FeatureIssue(
                        column=column,

                        issue_type="missing_encoding",

                        suggested_method="one_hot_encoding",

                        reason=(
                            f"{column} contains categorical "
                            "values without an encoding method."
                        )
                    )
                )

    # 7. Validate Remaining Features

    if not remaining_features:

        raise ValueError(
            "No features available for training"
        )

    # 8. Determine Training Readiness

    ready_for_training = len(issues) == 0

    # 9. Create Coverage Report

    coverage_report = FeatureCoverageReport(
        ready_for_training=ready_for_training,

        total_features=x_train.shape[1],

        dropped_features=dropped_features,

        remaining_features=remaining_features,

        issues=issues
    )

    return coverage_report