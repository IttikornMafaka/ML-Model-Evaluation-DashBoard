"""Run from the project root. Read-only unless --apply is specified."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import UUID, uuid4

from src.services import experiment_service as service

parser = argparse.ArgumentParser()
parser.add_argument("--apply", action="store_true")
parser.add_argument("--id", type=UUID, default=UUID("97e69fad-d388-4f47-b279-2ab5cabb069e"))
args = parser.parse_args()
eid = str(args.id)
folder = Path(service.get_experiment_path(eid))
path = folder / "approval.json"
print("Approval file:", path.resolve())
original = path.read_bytes()
raw = json.loads(original)
print("On disk:", raw.get("additional_operations", "FIELD MISSING"))
saved = service.load_experiment_approval(eid)
print("After load:", saved.additional_operations)
if raw.get("additional_operations") or saved.additional_operations:
    raise SystemExit("Existing manual operations detected. Review them before changing this plan.")

expected = [("Age", "median_imputation"), ("Embarked", "mode_imputation"),
            ("Fare", "standard_scaler")]
suggestions = service.load_experiment_suggestions(eid).suggestions
if [(s.column, s.method) for s in suggestions] != expected:
    raise SystemExit("Suggestions changed. Review the current suggestions first.")
if len(saved.decisions) != 3 or any(
    d.decision != "approved" or d.selected_method != s.method or d.suggestion != s
    for d, s in zip(saved.decisions, suggestions)
):
    raise SystemExit("Saved decisions differ from the three approved suggestions. Review first.")

ops = [{"column": c, "method": "drop_column"} for c in ["PassengerId", "Name", "Ticket", "Cabin"]]
ops += [{"column": c, "method": "one_hot_encoding"} for c in ["Sex", "Embarked"]]
body = {"decisions": [{"suggestion_index": i, "decision": "approved"} for i in range(3)],
        "additional_operations": ops}
print("Proposed approval:", json.dumps(body, indent=2))
request = service.ApprovalRequest.model_validate(body)
report = service.ApprovalReport(decisions=saved.decisions,
                                additional_operations=request.additional_operations)
for name, model in [("ApprovalRequest", request), ("ApprovalReport", report)]:
    if model.model_dump(mode="json").get("additional_operations") != ops:
        raise SystemExit(f"{name} lost manual operations. Check schema.")
    print(name, "OK")
x_train, *_ = service.prepare_experiment_data(eid)
print("Checking combined plan before saving...")
service._build_approved_preprocessor(x_train, report)
print("Preprocessor OK")
if not args.apply:
    raise SystemExit("Preview only. Run with --apply if you approve these operations.")
if path.read_bytes() != original or service.load_experiment_suggestions(eid).suggestions != suggestions:
    raise SystemExit("Experiment changed. Check again.")
backup = folder / f"approval-{uuid4().hex}.bak"
backup.write_bytes(original)
print("Backup:", backup)
url = f"http://127.0.0.1:8000/experiments/{eid}/approval"
req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
try:
    with urlopen(req, timeout=60) as response:
        print("POST approval:", response.status)
        result = json.load(response)
except HTTPError as exc:
    raise SystemExit(f"POST approval {exc.code}: {exc.read().decode(errors='replace')}") from exc
print("API:", result.get("additional_operations", "FIELD MISSING"))
stored = json.loads(path.read_bytes())
print("Saved:", stored.get("additional_operations", "FIELD MISSING"))
loaded = service.load_experiment_approval(eid)
print("Reloaded:", loaded.additional_operations)
if stored.get("additional_operations") != ops or loaded.model_dump(mode="json").get("additional_operations") != ops:
    raise SystemExit("Storage mismatch. Check server working directory and save_report/load_report.")
if loaded.decisions != saved.decisions:
    raise SystemExit("Saved decisions changed. Review before training.")
service._build_approved_preprocessor(x_train, loaded)
print("READY: verified 6 saved manual operations. Training has not started.")
