import argparse, json, re, hashlib, csv
from pathlib import Path
from collections import Counter

def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def curate(input_path, output_path, report_path, min_chars=25):
    seen, kept, rejects = set(), [], []
    reasons = Counter()
    with open(input_path, encoding="utf-8") as src:
        for line_no, line in enumerate(src, 1):
            try:
                row = json.loads(line)
                text = normalize(str(row.get("text", "")))
                if len(text) < min_chars:
                    reasons["too_short_or_empty"] += 1
                    rejects.append({"line": line_no, "reason": "too_short_or_empty"})
                    continue
                key = digest(text)
                if key in seen:
                    reasons["exact_duplicate"] += 1
                    rejects.append({"line": line_no, "reason": "exact_duplicate"})
                    continue
                seen.add(key)
                kept.append({"id": row.get("id", f"row_{line_no}"),
                             "source": row.get("source", "unknown"),
                             "text": text, "sha256": key,
                             "char_count": len(text)})
            except (json.JSONDecodeError, TypeError):
                reasons["invalid_json"] += 1
                rejects.append({"line": line_no, "reason": "invalid_json"})
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as dst:
        for row in kept:
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"input_records": len(kept) + len(rejects),
              "retained_records": len(kept), "rejected_records": len(rejects),
              "rejection_reasons": dict(reasons),
              "retention_rate": round(len(kept)/(len(kept)+len(rejects)), 3)
                                if kept or rejects else 0}
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps({"summary": report, "rejected": rejects},
                                             indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw_text.jsonl")
    ap.add_argument("--output", default="outputs/curated.jsonl")
    ap.add_argument("--report", default="outputs/quality_report.json")
    args = ap.parse_args()
    print(json.dumps(curate(args.input, args.output, args.report), indent=2))
