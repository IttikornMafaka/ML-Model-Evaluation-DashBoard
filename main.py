from src.data.loader import Dataloader
from src.data.inspector import DataInspector
from src.ai.data_advisor import generate_suggestions
from src.schemas.suggestion import SuggestionReport
from src.schemas.inspection import InspectionReport
from src.workflow.human_review import review_suggestion , get_apptroved_suggestion

# 1. Data Loading
loader = Dataloader()

dataframe = loader.load("data/sample.csv")

print("Data Loading Successful")
print(dataframe.head())


# 2. Data Inspection (ตรวจสอบ Data)
inspector = DataInspector(dataframe)

raw_report = inspector.inspect()

print("\nRaw Inspection Report")
print(raw_report)


# 3. Pydantic Validation
report = InspectionReport.model_validate(raw_report)

print("\nSchema Validation Successful")
print(report.model_dump_json(indent=2))

# 4. Generate AI Suggestions
suggestions = generate_suggestions(report)

print("\nAI Suggestion Report")
print(suggestions.model_dump_json(indent=2))

# Human-in-the-Loop
approval_report = review_suggestion(suggestions)

print("\nApproval Report")
print(approval_report.model_dump_json(indent=2))


# Filter Approved Suggestions
approved_suggestions = get_approved_suggestions(
    approval_report
)

print("\nApproved Suggestions")

for decision in approved_suggestions:
    print(f"Column: {decision.suggestion.column}")
    print(f"Method: {decision.selected_method}")
    print(f"Decision: {decision.decision}")
