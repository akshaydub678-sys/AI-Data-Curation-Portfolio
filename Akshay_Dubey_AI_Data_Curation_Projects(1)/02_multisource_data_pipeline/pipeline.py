import argparse, json, csv
from pathlib import Path
from collections import Counter

REQUIRED = ("record_id", "title", "body")

def process(input_path, output_dir):
    rows = json.loads(Path(input_path).read_text(encoding="utf-8"))
    valid, rejected, seen = [], [], set()
    counts = Counter()
    for i, row in enumerate(rows, 1):
        missing = [k for k in REQUIRED if not str(row.get(k, "")).strip()]
        if missing:
            rejected.append({"row": i, "reason": "missing:" + ",".join(missing)})
            counts["missing_required_field"] += 1
            continue
        rid = (row["source"], row["record_id"])
        if rid in seen:
            rejected.append({"row": i, "reason": "duplicate_source_record_id"})
            counts["duplicate"] += 1
            continue
        seen.add(rid)
        clean = {k: str(v).strip() for k, v in row.items()}
        valid.append(clean)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    (out/"processed.json").write_text(json.dumps(valid, indent=2), encoding="utf-8")
    if valid:
        with open(out/"processed.csv", "w", newline="", encoding="utf-8") as f:
            w=csv.DictWriter(f, fieldnames=list(valid[0])); w.writeheader(); w.writerows(valid)
    report={"input_records":len(rows),"valid_records":len(valid),
            "rejected_records":len(rejected),"issues":dict(counts),"rejected":rejected}
    (out/"pipeline_report.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default="data/sample_records.json")
    ap.add_argument("--output-dir",default="outputs")
    a=ap.parse_args()
    print(json.dumps(process(a.input,a.output_dir),indent=2))
