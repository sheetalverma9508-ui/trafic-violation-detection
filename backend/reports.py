"""Violation report generation (CSV & JSON) from SQLite records."""

import csv
import io
import json
import pathlib
from typing import Any

from database.db import list_violations


def build_csv_report(
    *,
    search: str = "",
    violation_type: str = "",
    date_filter: str = "",
    db_path: pathlib.Path | None = None,
) -> str:
    """Return a formatted CSV string of filtered violation records."""
    rows = list_violations(
        search=search,
        violation_type=violation_type,
        date_filter=date_filter,
        limit=5000,
        db_path=db_path,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Violation ID",
            "Vehicle Number",
            "Violation Type",
            "Date",
            "Time",
            "Detection Confidence (%)",
            "Evidence Image",
            "Source Video",
        ]
    )
    for row in rows:
        conf_pct = round(float(row["detection_confidence"]) * 100, 2)
        writer.writerow(
            [
                row["violation_id"],
                row["vehicle_number"],
                row["violation_type"],
                row["date"],
                row["time"],
                conf_pct,
                row["evidence_image"],
                row.get("source_video", ""),
            ]
        )
    return buf.getvalue()


def build_json_report(
    *,
    search: str = "",
    violation_type: str = "",
    date_filter: str = "",
    db_path: pathlib.Path | None = None,
) -> str:
    """Return a formatted JSON report of filtered violation records."""
    rows: list[dict[str, Any]] = list_violations(
        search=search,
        violation_type=violation_type,
        date_filter=date_filter,
        limit=5000,
        db_path=db_path,
    )
    return json.dumps({"total_records": len(rows), "violations": rows}, indent=2)
