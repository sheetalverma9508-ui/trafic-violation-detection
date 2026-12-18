-- SQLite Schema for AI-Based Traffic Violation Detection System

CREATE TABLE IF NOT EXISTS violations (
    violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    vehicle_number TEXT NOT NULL DEFAULT 'UNREADABLE',
    violation_type TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    evidence_image TEXT NOT NULL,
    detection_confidence REAL NOT NULL,
    source_video TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type);
CREATE INDEX IF NOT EXISTS idx_violations_date ON violations(date);
CREATE INDEX IF NOT EXISTS idx_violations_vehicle ON violations(vehicle_number);

CREATE TABLE IF NOT EXISTS detection_runs (
    run_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    total_vehicles_detected INTEGER NOT NULL DEFAULT 0,
    total_violations_detected INTEGER NOT NULL DEFAULT 0,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    annotated_video TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
