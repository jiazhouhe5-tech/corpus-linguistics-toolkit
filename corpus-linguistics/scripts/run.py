"""Collect and analyze a configured corpus. Input files remain read-only."""
import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from acquire import collect
from lexical import Tokenizer, analyse
from models import comet, sentiment, topics
from statistics_tools import compare

PRESETS = {
    "collect": [], "usage": [], "describe": ["lexical", "ngrams"],
    "compare": ["lexical", "ngrams", "collocations"],
    "discourse": ["ngrams", "textrank", "collocations", "topics"],
    "sentiment": ["sentiment"], "translation": ["lexical"],
}
MODULES = {"lexical", "ngrams", "textrank", "collocations", "constructions", "topics", "sentiment", "comet"}


def read_rows(path, sheet=None):
    ext = path.suffix.lower()
    if path.is_dir():
        for child in sorted(path.glob("*.txt")):
            yield from read_rows(child)
    elif ext == ".txt":
        yield {"text": path.read_text(encoding="utf-8-sig"), "title": path.stem,
               "location": str(path)}
    elif ext == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    yield {"location": f"{path}#{number}", **json.loads(line)}
    elif ext == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for number, row in enumerate(csv.DictReader(stream), 2):
                yield {"location": f"{path}#{number}", **row}
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            page = book[sheet] if sheet else book.active
            entries = page.values
            names = next(entries, ())
            for number, row in enumerate(entries, 2):
                yield {"location": f"{path}#{page.title}:{number}", **dict(zip(names, row))}
        finally:
            book.close()
    else:
        raise ValueError(f"Unsupported input: {path}")


def clean_body(text):
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def date_key(value):
    match = re.match(r"^([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})", value)
    if not match:
        return ""
    from datetime import date
    try:
        return date(*map(int, match.groups())).isoformat()
    except ValueError:
        return ""


def import_documents(config, base, audit):
    documents, seen_content, seen_ids = [], set(), set()
    for source in config["sources"]:
        web = "urls" in source
        if web == ("path" in source):
            raise ValueError("Each source must have exactly one of urls or path")
        raw_rows = collect(source, config, audit) if web else read_rows(
            base / source["path"], source.get("sheet"))
        accepted = 0
        for raw in raw_rows:
            row = {**raw, **{key: raw.get(col) for key, col in source.get("columns", {}).items()}}
            text = clean_body(row.get("text"))
            group = str(source.get("group") or row.get("group") or "corpus")
            target_lang = str(source.get("language") or config.get("language") or "").lower().split("-")[0]
            lang = str(row.get("language") or ("" if web else target_lang)).lower().split("-")[0]
            day = date_key(str(row.get("date") or ""))
            date_required = config.get("start") or config.get("end")
            location = row.get("url") or row.get("location") or ""
            entry = {"group": group, "location": location}
            if len(text) < int(config.get("min_chars", 120 if web else 1)):
                entry["status"] = "short_or_empty_body"
            elif target_lang and lang != target_lang:
                entry["status"] = "wrong_language" if lang else "unverified_language"
            elif date_required and (not day or day < config.get("start", "0000") or
                                    day > config.get("end", "9999")):
                entry["status"] = "outside_date_range" if day else "missing_date"
            elif config.get("include_any") and not any(
                word.casefold() in (str(row.get("title") or "") + "\n" + text).casefold()
                for word in config["include_any"]
            ):
                entry["status"] = "off_topic"
            else:
                pair = str(row.get("pair_id") or "")
                content = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
                dedup_key = (group, pair, content)
                doc_id = str(row.get("doc_id") or hashlib.sha256(
                    f"{group}|{pair}|{location}|{content}".encode()).hexdigest()[:16])
                if dedup_key in seen_content and config.get("deduplicate", True):
                    entry["status"] = "duplicate_body"
                elif doc_id in seen_ids:
                    raise ValueError(f"Duplicate doc_id {doc_id}: {location}")
                else:
                    seen_content.add(dedup_key)
                    seen_ids.add(doc_id)
                    documents.append({
                        "doc_id": doc_id, "group": group, "language": lang, "date": day,
                        "url": str(row.get("url") or ""), "location": str(location),
                        "title": str(row.get("title") or ""), "pair_id": pair, "text": text,
                        "src": str(row.get("src") or ""), "ref": str(row.get("ref") or ""),
                    })
                    entry.update(status="included", doc_id=doc_id)
                    accepted += 1
            audit.append(entry)
            if web and accepted >= int(config.get("crawl", {}).get("max_documents", 20)):
                audit.append({"group": group, "location": "", "status": "document_cap_reached"})
                break
    return documents


def write_csv(path, rows, columns=()):
    names = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, names)
        if names:
            writer.writeheader()
            writer.writerows(rows)


def run(config, base, out):
    profile = config.get("profile", "collect")
    modules = config.get("modules", "auto")
    if modules == "auto":
        modules = list(PRESETS[profile])
        if config.get("nodes") and "collocations" not in modules:
            modules.append("collocations")
        if config.get("patterns"):
            modules.append("constructions")
    if not isinstance(modules, list) or set(modules) - MODULES:
        raise ValueError(f"Invalid module list: {modules}")
    out.mkdir(parents=True, exist_ok=False)
    audit = []
    records = import_documents(config, base, audit)
    if config.get("modules", "auto") == "auto" and profile == "translation" and records:
        if all(d["src"] and (d["ref"] or config.get("comet_qe")) for d in records):
            modules.append("comet")
    write_csv(out / "audit.csv", audit, ("group", "location", "status"))
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out / "corpus.txt").write_text("\n\n".join(
        f"[{d['doc_id']} | {d['group']} | {d['date']}] {d['title']}\n{d['location']}\n\n{d['text']}"
        for d in records), encoding="utf-8")

    tables, states = {}, {}
    units = [{key: d[key] for key in ("doc_id", "group", "pair_id")} for d in records]
    tokenizer = Tokenizer(config)
    for module in dict.fromkeys(modules):
        try:
            if not records:
                raise ValueError("No eligible documents in audit.csv")
            if module == "topics":
                produced = topics(records, tokenizer, config, out, base)
            elif module == "sentiment":
                produced = sentiment(records, config, base)
            elif module == "comet":
                produced = comet(records, config, base)
            else:
                produced = analyse(module, records, tokenizer, config)
            tables.update(produced)
            if module in {"lexical", "sentiment", "comet"}:
                by_id = {row["doc_id"]: row for row in produced[module]}
                for unit in units:
                    unit.update(by_id.get(unit["doc_id"], {}))
            states[module] = "completed"
        except Exception as error:
            states[module] = f"{type(error).__name__}: {error}"
    spec = config.get("statistics")
    if spec:
        try:
            rows = list(read_rows(base / spec["input"])) if spec.get("input") else units
            tables.update(compare(rows, spec))
            states["statistics"] = ("completed" if "statistics_test" in tables else
                                    tables["statistics_note"][0]["reason"])
        except Exception as error:
            states["statistics"] = f"{type(error).__name__}: {error}"
    for name, rows in tables.items():
        write_csv(out / (name + ".csv"), rows)
    evidence = [row for name, rows in tables.items() if name.endswith("_evidence") for row in rows]
    write_csv(out / "evidence.csv", evidence, ("metric", "item", "group", "doc_id", "url",
                                               "location", "start", "end", "quote"))
    if config.get("export_xlsx"):
        try:
            from openpyxl import Workbook
            from openpyxl.cell import WriteOnlyCell
            book = Workbook(write_only=True)
            for name, rows in {"corpus": records, "audit": audit}.items():
                sheet = book.create_sheet(name)
                names = list(dict.fromkeys(k for row in rows for k in row))
                sheet.append(names)
                for row in rows:
                    values = []
                    for key in names:
                        cell = WriteOnlyCell(sheet, value=str(row.get(key, ""))[:32767])
                        cell.data_type = "s"
                        values.append(cell)
                    sheet.append(values)
            book.save(out / "corpus.xlsx")
            states["xlsx"] = "completed"
        except Exception as error:
            states["xlsx"] = f"{type(error).__name__}: {error}"
    counts = {group: sum(d["group"] == group for d in records)
              for group in sorted({d["group"] for d in records})}
    summary = {"documents": len(records), "groups": counts, "modules": states, "configuration": config}
    (out / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if records and all(s == "completed" for s in states.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSON study configuration or a public seed URL")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.input.startswith(("https://", "http://")):
        return run({"sources": [{"urls": [args.input]}]}, Path.cwd(), args.out)
    path = Path(args.input).resolve()
    return run(json.loads(path.read_text(encoding="utf-8-sig")), path.parent, args.out)


if __name__ == "__main__":
    sys.exit(main())
