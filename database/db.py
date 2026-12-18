"""SQLite database access layer for violation records and detection runs."""

from contextlib import contextmanager
from datetime import datetime
import pathlib
import sqlite3
from typing import Any

from backend.config import DATABASE_PATH, SCHEMA_PATH


def init_db(db_path: pathlib.Path | None = None) -> pathlib.Path:
    """Initialize SQLite database tables from schema.sql."""
    target = pathlib.Path(db_path or DATABASE_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(target) as conn:
        conn.executescript(schema_sql)
        conn.commit()
    return target


@contextmanager
def get_connection(db_path: pathlib.Path | None = None):
    """Yield a row-factory-enabled SQLite connection."""
    target = pathlib.Path(db_path or DATABASE_PATH)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_violation(
    *,
    vehicle_number: str,
    violation_type: str,
    evidence_image: str,
    detection_confidence: float,
    date_str: str | None = None,
    time_str: str | None = None,
    source_video: str = "",
    db_path: pathlib.Path | None = None,
) -> int:
    """Insert a confirmed traffic violation record and return its violation_id."""
    now = datetime.now()
    v_date = date_str or now.strftime("%Y-%m-%d")
    v_time = time_str or now.strftime("%H:%M:%S")
    created_at = now.isoformat(timespec="seconds")

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO violations (
                vehicle_number, violation_type, date, time,
                evidence_image, detection_confidence, source_video, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (vehicle_number or "UNREADABLE").strip().upper(),
                violation_type,
                v_date,
                v_time,
                evidence_image,
                round(float(detection_confidence), 4),
                source_video,
                created_at,
            ),
        )
        return int(cur.lastrowid)


def list_violations(
    *,
    search: str = "",
    violation_type: str = "",
    date_filter: str = "",
    limit: int = 200,
    db_path: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Query violation records with optional search, type, and date filters."""
    clauses = []
    params: list[Any] = []

    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(UPPER(vehicle_number) LIKE UPPER(?) OR UPPER(violation_type) LIKE UPPER(?) OR CAST(violation_id AS TEXT) LIKE ?)")
        params.extend([like, like, like])

    if violation_type.strip() and violation_type.strip().lower() != "all":
        clauses.append("violation_type = ?")
        params.append(violation_type.strip())

    if date_filter.strip():
        clauses.append("date = ?")
        params.append(date_filter.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT violation_id, vehicle_number, violation_type, date, time,
               evidence_image, detection_confidence, source_video, created_at
        FROM violations
        {where_sql}
        ORDER BY violation_id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def delete_violation(violation_id: int, db_path: pathlib.Path | None = None) -> bool:
    """Delete a violation record by ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM violations WHERE violation_id = ?", (int(violation_id),))
        return cur.rowcount > 0


def clear_all_violations(db_path: pathlib.Path | None = None) -> None:
    """Clear all violation and run records (useful for fresh demos/tests)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM violations")
        conn.execute("DELETE FROM detection_runs")


def record_detection_run(
    *,
    run_id: str,
    source_name: str,
    source_type: str,
    total_vehicles_detected: int,
    total_violations_detected: int,
    frames_processed: int,
    status: str = "completed",
    annotated_video: str = "",
    db_path: pathlib.Path | None = None,
) -> None:
    """Insert or update a detection run summary."""
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO detection_runs (
                run_id, source_name, source_type, total_vehicles_detected,
                total_violations_detected, frames_processed, status, annotated_video, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                total_vehicles_detected = excluded.total_vehicles_detected,
                total_violations_detected = excluded.total_violations_detected,
                frames_processed = excluded.frames_processed,
                status = excluded.status,
                annotated_video = excluded.annotated_video
            """,
            (
                run_id,
                source_name,
                source_type,
                int(total_vehicles_detected),
                int(total_violations_detected),
                int(frames_processed),
                status,
                annotated_video,
                now_iso,
            ),
        )


def get_dashboard_stats(db_path: pathlib.Path | None = None) -> dict[str, Any]:
    """Compute aggregated KPI totals and chart breakdown from SQLite."""
    with get_connection(db_path) as conn:
        row_vehicles = conn.execute(
            "SELECT COALESCE(SUM(total_vehicles_detected), 0) AS total_vehicles FROM detection_runs"
        ).fetchone()
        total_vehicles = int(row_vehicles["total_vehicles"]) if row_vehicles else 0

        type_rows = conn.execute(
            """
            SELECT violation_type, COUNT(*) AS cnt
            FROM violations
            GROUP BY violation_type
            """
        ).fetchall()
        by_type = {r["violation_type"]: int(r["cnt"]) for r in type_rows}

        date_rows = conn.execute(
            """
            SELECT date, COUNT(*) AS cnt
            FROM violations
            GROUP BY date
            ORDER BY date ASC
            LIMIT 14
            """
        ).fetchall()
        daily_trend = [{"date": r["date"], "count": int(r["cnt"])} for r in date_rows]

        recent_runs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM detection_runs ORDER BY created_at DESC LIMIT 8"
            ).fetchall()
        ]

    helmet_cnt = by_type.get("Helmet Violation", 0)
    triple_cnt = by_type.get("Triple Riding", 0)
    red_light_cnt = by_type.get("Red Light Violation", 0)
    total_violations = sum(by_type.values())

    return {
        "total_vehicles_detected": total_vehicles,
        "total_violations_detected": total_violations,
        "helmet_violations": helmet_cnt,
        "triple_riding_violations": triple_cnt,
        "red_light_violations": red_light_cnt,
        "violations_by_type": by_type,
        "daily_trend": daily_trend,
        "recent_runs": recent_runs,
    }
