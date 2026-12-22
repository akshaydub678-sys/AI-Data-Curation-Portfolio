import argparse, csv, json
from pathlib import Path
from collections import Counter, defaultdict

ALLOWED={"positive","negative","neutral"}

def evaluate(path, out_path):
    rows=list(csv.DictReader(open(path,encoding="utf-8")))
    issues=[]; by_item=defaultdict(list); labels=Counter()
    for n,row in enumerate(rows,2):
        if not row.get("text","").strip():
            issues.append({"line":n,"issue":"empty_text"})
        label=row.get("label","").strip().lower()
        if label not in ALLOWED:
            issues.append({"line":n,"issue":"invalid_label"})
        else:
            labels[label]+=1
        if row.get("item_id","").strip():
            by_item[row["item_id"]].append(label)
    disagreements=[]
    for item, vals in by_item.items():
        valid=[v for v in vals if v in ALLOWED]
        if len(set(valid))>1:
            disagreements.append({"item_id":item,"labels":valid})
    report={
      "annotation_rows":len(rows),
      "label_distribution":dict(labels),
      "empty_text_count":sum(x["issue"]=="empty_text" for x in issues),
      "invalid_label_count":sum(x["issue"]=="invalid_label" for x in issues),
      "items_with_annotator_disagreement":len(disagreements),
      "disagreements":disagreements,"issues":issues,
      "note":"Agreement is reported as disagreement cases; this is not a statistical inter-annotator agreement coefficient."
    }
    Path(out_path).parent.mkdir(parents=True,exist_ok=True)
    Path(out_path).write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default="data/annotations.csv")
    ap.add_argument("--output",default="outputs/annotation_report.json")
    a=ap.parse_args()
    print(json.dumps(evaluate(a.input,a.output),indent=2))
