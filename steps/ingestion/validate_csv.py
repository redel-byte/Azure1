"""Read-only CSV validation; optionally compare a downloaded copy byte for byte."""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", nargs="?", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data/raw/dataset-electric.csv")
parser.add_argument("--compare", type=Path, help="Downloaded destination CSV")
parser.add_argument("--output", type=Path, help="Write the JSON evidence report here")
args = parser.parse_args()
data = args.source.read_bytes()
text = data.decode("utf-8-sig", errors="strict")
dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
reader = csv.reader(io.StringIO(text, newline=""), dialect, strict=True)
header = next(reader)
issues = Counter()
timestamps = []
row_count = 0
for row in reader:
    row_count += 1
    if not row:
        issues["blank_records"] += 1
        continue
    if len(row) != len(header):
        issues["bad_column_count"] += 1
        continue
    record = dict(zip(header, row))
    stamp, consumption = record.get("Datetime", "").strip(), record.get("PJME_MW", "").strip()
    if not stamp:
        issues["missing_datetime"] += 1
    else:
        try:
            timestamps.append(datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            issues["invalid_datetime"] += 1
    if not consumption:
        issues["missing_PJME_MW"] += 1
    else:
        try:
            value = float(consumption)
            if not math.isfinite(value):
                issues["invalid_or_nonfinite_PJME_MW"] += 1
            elif value < 0:
                issues["negative_PJME_MW"] += 1
        except ValueError:
            issues["invalid_or_nonfinite_PJME_MW"] += 1

counts = Counter(timestamps)
ordered = sorted(counts)
format_checks = ["blank_records", "bad_column_count", "missing_datetime", "invalid_datetime",
                 "missing_PJME_MW", "invalid_or_nonfinite_PJME_MW"]
report = {
    "source": str(args.source.resolve()), "bytes": len(data),
    "sha256": hashlib.sha256(data).hexdigest().upper(),
    "md5_base64": base64.b64encode(hashlib.md5(data).digest()).decode("ascii"),
    "encoding_observed": "ASCII-only, valid UTF-8" if data.isascii() else "valid UTF-8",
    "utf8_bom": data.startswith(b"\xef\xbb\xbf"), "delimiter": dialect.delimiter,
    "header": header, "expected_header_exact": header == ["Datetime", "PJME_MW"],
    "data_records": row_count,
    **{name: issues[name] for name in format_checks + ["negative_PJME_MW"]},
    "duplicate_timestamp_groups": sum(count > 1 for count in counts.values()),
    "duplicate_timestamp_extra_records": sum(count - 1 for count in counts.values()),
    "nonhourly_gaps_seconds": dict(Counter(
        int((b - a).total_seconds()) for a, b in zip(ordered, ordered[1:])
        if (b - a).total_seconds() != 3600)),
    "min_datetime": str(ordered[0]) if ordered else None,
    "max_datetime": str(ordered[-1]) if ordered else None,
}
report["format_valid"] = report["expected_header_exact"] and row_count > 0 and not any(
    issues[name] for name in format_checks)
if args.compare:
    copied = args.compare.read_bytes()
    report["destination_comparison"] = {
        "downloaded_file": str(args.compare.resolve()), "bytes": len(copied),
        "sha256": hashlib.sha256(copied).hexdigest().upper(), "byte_identical": copied == data,
    }
result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
if args.output:
    args.output.write_text(result, encoding="utf-8")
print(result, end="")
raise SystemExit(0 if report["format_valid"] and (
    not args.compare or report["destination_comparison"]["byte_identical"]) else 1)
