from src.schemas.inspection import InspectionReport

from src.schemas.suggestion import DataSuggestion,SuggestionReport

def determine_data_quality(inspection_report: InspectionReport,suggestions: list[DataSuggestion]) -> str:

    # ตรวจสอบเปอร์เซ็นต์ Missing Values สูงสุด
    max_missing = max(inspection_report.missing_percentage.values(),default=0.0)

    # ตรวจสอบจำนวน Duplicate Rows
    duplicate_rows = inspection_report.duplicate_rows

    # ตรวจสอบจำนวน Outliers
    total_outliers = sum(inspection_report.outliers.values())

    # ตรวจสอบคำแนะนำที่มี Severity สูง
    has_high_severity = any(
        suggestion.severity == "high"
        for suggestion in suggestions
    )

    # ประเมินระดับคุณภาพข้อมูล
    if max_missing >= 70:
        return "poor"

    if (
        has_high_severity
        or max_missing > 0
        or duplicate_rows > 0
        or total_outliers > 0
    ):
        return "need_review"

    return "good"

def generate_fallback_summary(inspection_report: InspectionReport,suggestions: list[DataSuggestion]) -> str:

    # จำนวน Rows
    total_rows = inspection_report.overview.total_rows

    # จำนวน Columns
    total_columns = inspection_report.overview.total_columns

    # จำนวน Missing Values ทั้งหมด
    total_missing = sum(
        inspection_report.missing_values.values()
    )

    # จำนวน Column ที่มี Missing Values
    missing_columns = sum(
        1
        for count in inspection_report.missing_values.values()
        if count > 0
    )

    # จำนวน Duplicate Rows
    duplicate_rows = inspection_report.duplicate_rows

    # จำนวน Outlier Values
    total_outliers = sum(
        inspection_report.outliers.values()
    )

    # จำนวนคำแนะนำ
    total_suggestions = len(suggestions)

    summary = (
        f"The dataset contains {total_rows} rows "
        f"and {total_columns} columns. "
        f"There are {total_missing} missing values "
        f"across {missing_columns} columns, "
        f"{duplicate_rows} duplicate rows, "
        f"and {total_outliers} potential outlier values. "
        f"The rule-based advisor generated "
        f"{total_suggestions} preprocessing suggestions. "
        f"AI analysis was unavailable."
    )

    return summary

def generate_fallback_report(inspection_report: InspectionReport,rule_suggestions: list[DataSuggestion]) -> SuggestionReport:

    # 1. Determine Data Quality
    data_quality_status = determine_data_quality(
        inspection_report=inspection_report,
        suggestions=rule_suggestions
    )

    # 2. Generate Summary
    summary = generate_fallback_summary(
        inspection_report=inspection_report,
        suggestions=rule_suggestions
    )

    # 3. Create Suggestion Report
    fallback_report = SuggestionReport(
        summary=summary,
        data_quality_status=data_quality_status,
        suggestions=rule_suggestions
    )

    return fallback_report