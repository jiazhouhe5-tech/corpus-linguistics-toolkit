"""Rebuild the public disclosure demo from a dated, manually annotated sample."""
import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
FIELDS = ("metric", "scope", "status", "basis")
PATTERNS = {
    "ACV": r"annual contract value|\bacv\b",
    "Net new ARR": r"net new arr",
    "ARR": r"\barr\b|annualized renewal run.rate",
    "Net retention": r"net retention",
    "Renewal rate": r"renewal rate",
    "cRPO": r"\bcrpo\b|current remaining performance obligations",
    "RPO": r"\brpo\b|remaining performance obligations",
    "Subscription revenue": r"subscription revenue",
    "Services revenue": r"professional services and other revenue",
    "Revenue": r"\brevenue\b",
    "Gross margin": r"gross margin",
    "Operating income": r"operating income",
    "Operating cash flow": r"operating cash flow",
    "Free cash flow": r"free cash flow",
    "Buyback authorization": r"authorized a buyback",
}
SIMPLE_METRICS = {
    "Revenue": "revenue", "ARR": "arr", "ACV": "annual contract value", "Gross margin": "gross margin",
    "Operating income": "operating income", "Free cash flow": "free cash flow", "cRPO": "crpo", "RPO": "rpo",
}
OPERATING_KPIS = {"ACV", "ARR", "Net new ARR", "Net retention", "Renewal rate", "cRPO", "RPO"}


def load_sample():
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    with (HERE / "disclosures.tsv").open(encoding="utf-8", newline="") as stream:
        sample = list(csv.DictReader(stream, delimiter="\t"))
    if len({row["id"] for row in sample}) != len(sample):
        raise ValueError("Disclosure IDs must be unique")
    return sample, sources


def classify(text, simple=False):
    statement = text.lower()
    if simple:
        metric = next((key for key, value in SIMPLE_METRICS.items() if value in statement), "Review")
        status = "Guidance" if "expects" in statement or "guidance" in statement else "Actual"
        scope = "Company"
    else:
        metric = next((key for key, pattern in PATTERNS.items() if re.search(pattern, statement)), "Review")
        status = ("Guidance" if re.search(r"guided|expects|project|on track|guidance", statement) else
                  "Authorization" if "authorized" in statement else "Actual")
        scope = "Product" if "now assist" in statement and metric == "ACV" else "Company"
    if "non-gaap" in statement:
        basis = "Non-GAAP"
    elif "constant-currency" in statement:
        basis = "Constant currency"
    elif "gaap" in statement or metric == "Operating cash flow":
        basis = "GAAP"
    elif metric in OPERATING_KPIS:
        basis = "Operating KPI"
    elif metric == "Buyback authorization":
        basis = "Capital allocation"
    else:
        basis = "Review"
    return {"metric": metric, "scope": scope, "status": status, "basis": basis}


def display_record(example, source, prediction):
    return {
        "id": example["id"], "company": source["company"], "period": example["period"],
        "amount_locator": example["anchor"], "context": example["context"],
        "source_title": source["title"], "locator": example["locator"], "url": source["url"],
        "source_anchor": source["url"] if "#" in source["url"] else (
            source["url"] + "#:~:text=" + quote(example["anchor"], safe="")),
        **prediction,
    }


def save_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build(out):
    sample, sources = load_sample()
    evidence, results = [], []
    exact = Counter()
    for row in sample:
        prediction = classify(row["context"])
        baseline = classify(row["context"], simple=True)
        items = {"id": row["id"]}
        for field in FIELDS:
            want = row["expected_" + field]
            items.update({f"expected_{field}": want, f"rule_{field}": prediction[field],
                          f"keyword_{field}": baseline[field]})
            exact[f"rule_{field}"] += prediction[field] == want
            exact[f"keyword_{field}"] += baseline[field] == want
        source = sources[row["source"]]
        items["source_url"] = source["url"]
        results.append(items)
        evidence.append(display_record(row, source, prediction))
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "evidence.csv", evidence)
    save_csv(out / "evaluation.csv", results)
    report = {"sample_size": len(sample), "correct_fields": dict(exact),
              "tested_fields": list(FIELDS), "evaluation": "curated development sample"}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sys.path.insert(0, str(HERE.parent / "corpus-linguistics" / "scripts"))
    from run import run

    corpus = out / "case-input.jsonl"
    corpus.write_text("".join(json.dumps({
        "doc_id": row["id"], "group": row["company"], "text": row["context"],
        "url": row["url"], "title": row["source_title"]}, ensure_ascii=False) + "\n" for row in evidence),
        encoding="utf-8")
    run({"sources": [{"path": corpus.name}], "language": "en", "profile": "collect",
         "modules": ["constructions"], "deduplicate": False,
         "patterns": {"commercial_metrics": r"\b(?:arr|acv|annual contract value|net retention)\b"}},
        out, out / "corpus-run")

    payload = json.dumps({"records": evidence, "summary": report}, ensure_ascii=False).replace("<", "\\u003c")
    dashboard = (HERE / "dashboard.html").read_text(encoding="utf-8")
    for name in ("brief.html", "AI-Disclosure-Evidence.xlsx"):
        companion = HERE.parent / "docs" / name
        if companion.is_file():
            shutil.copyfile(companion, out / name)
    (out / "index.html").write_text(dashboard.replace("__DEMO_DATA__", payload), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo-run"), help="new run directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    build(args.out.resolve())
