from src.schemas.suggestion import DataSuggestion,SuggestionReport
from src.schemas.approval import SuggestionDecision,ApprovalReport

def display_suggestion(suggestion:DataSuggestion) -> None : 
    print(f"Column : {suggestion.column}")
    print(f"Issue Type : {suggestion.issue_type}")
    print(f"Severity : {suggestion.severity}")
    print(f"Description : {suggestion.description}")
    print(f"Evidence : {suggestion.evidence}")
    print(f"Recommendation : {suggestion.recommendation}")
    print(f"Method : {suggestion.method}")
    print(f"Reason : {suggestion.reason}")
            
# a:b a = ชื่อตัวแปรที่ใช้รับข้อมูลเข้ามา b = ประเภทข้อมูลที่คาดว่าจะรับเข้ามา
def review_suggestion(report:SuggestionReport)->ApprovalReport :
    decisions = []
    
    for suggestion in report.suggestions : 
        display_suggestion(suggestion)
        decision = get_user_decision(suggestion)
        decision.append(decision)
    return ApprovalReport(decision=decisions)

SUPPORTED_METHODS = {
    "missing_values": [
        "mean_imputation",
        "median_imputation",
        "mode_imputation",
        "drop_rows"
    ],
    "outliers": [
        "iqr_capping",
        "iqr_removal"
    ],
    "duplicate": [
        "drop_duplicates"
    ],
    "encoding": [
        "one_hot_encoding",
        "ordinal_encoding"
    ],
    "scaling": [
        "standard_scaler",
        "minmax_scaler"
    ],
    "constant_feature": [
        "drop_column"
    ]
}

def get_modified_method(suggestion: DataSuggestion) -> str:
    # ดึงรายการ Method จาก Dictionary ตามประเภทปัญหาที่ AI ตรวจพบ
    
    methods = SUPPORTED_METHODS.get(suggestion.issue_type, [])

    if not methods:
        raise ValueError("No supported methods available")

    while True:
        for method in methods:
            print(method)

        selected_method = input("Select method: ").strip().lower()

        if selected_method in methods:
            return selected_method

        print("Invalid method. Please try again.")
        
# a:b a = ชื่อตัวแปรที่ใช้รับข้อมูลเข้ามา b = ประเภทข้อมูลที่คาดว่าจะรับเข้ามา
def user_decision(suggestion:DataSuggestion) -> SuggestionDecision : 
    while True : 
        decision = input("Approve (a) , rejected (r) , modified (m)").strip().lower()
        if decision == 'a' or 'approve' :
            return SuggestionDecision(suggestion=suggestion,decision="approved",selected_method=suggestion.method)
        elif decision == 'r' or 'rejected':
            return SuggestionDecision(suggestion=suggestion,decision="rejected",selected_method=None)
        elif decision == 'm' or 'modified' :
            selected_method = get_modified_method(suggestion)
            return SuggestionDecision(suggestion=suggestion,decision="modified",selected_method=selected_method)
        else : 
            print("Invalid input. Please try again.")

# คัดกรองคำแนะนำที่ผู้ใช้อนุญาตให้นำไปดำเนินการจริง
def get_apptroved_suggestion(report:ApprovalReport) -> list[SuggestionDecision] :
    approved_suggestions = []
    for decision in report.decisions : 
        if decision.decision in ["approved","modified"] :
            approved_suggestions.append(decision)
    return approved_suggestions
    