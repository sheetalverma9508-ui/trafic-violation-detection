"""Unit tests for SQLite schema and database operations."""

from database.db import (
    clear_all_violations,
    delete_violation,
    get_connection,
    get_dashboard_stats,
    init_db,
    insert_violation,
    list_violations,
    record_detection_run,
)


def test_schema_columns_and_crud(tmp_path):
    db_file = tmp_path / "test_traffic.db"
    init_db(db_file)

    with get_connection(db_file) as conn:
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(violations)").fetchall()]
    for required in [
        "violation_id",
        "vehicle_number",
        "violation_type",
        "date",
        "time",
        "evidence_image",
        "detection_confidence",
    ]:
        assert required in cols

    vid1 = insert_violation(
        vehicle_number="dl01ab1234",
        violation_type="Triple Riding",
        evidence_image="ev1.jpg",
        detection_confidence=0.87,
        date_str="2026-12-18",
        time_str="14:10:00",
        db_path=db_file,
    )
    vid2 = insert_violation(
        vehicle_number="MH12XY9988",
        violation_type="Red Light Violation",
        evidence_image="ev2.jpg",
        detection_confidence=0.92,
        date_str="2026-12-18",
        time_str="14:12:00",
        db_path=db_file,
    )
    record_detection_run(
        run_id="run1",
        source_name="junction.mp4",
        source_type="video",
        total_vehicles_detected=14,
        total_violations_detected=2,
        frames_processed=100,
        db_path=db_file,
    )

    all_rows = list_violations(db_path=db_file)
    assert len(all_rows) == 2
    assert all_rows[0]["violation_id"] == vid2
    assert all_rows[1]["vehicle_number"] == "DL01AB1234"

    filtered = list_violations(search="MH12", violation_type="Red Light Violation", db_path=db_file)
    assert len(filtered) == 1
    assert filtered[0]["violation_id"] == vid2

    stats = get_dashboard_stats(db_path=db_file)
    assert stats["total_vehicles_detected"] == 14
    assert stats["total_violations_detected"] == 2
    assert stats["triple_riding_violations"] == 1
    assert stats["red_light_violations"] == 1

    assert delete_violation(vid1, db_path=db_file) is True
    assert len(list_violations(db_path=db_file)) == 1

    clear_all_violations(db_path=db_file)
    assert list_violations(db_path=db_file) == []
