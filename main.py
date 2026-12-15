from src.data.loader import Dataloader
from src.data.inspector import DataInspector
from src.ai.data_advisor import generate_suggestions
from src.schemas.suggestion import SuggestionReport
from src.schemas.inspection import InspectionReport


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


# 5. Validate AI Output
assert isinstance(suggestions, SuggestionReport)


# 6. Display Result
print("\nAI Data Advisor Result")

print(suggestions.model_dump_json(indent=4))