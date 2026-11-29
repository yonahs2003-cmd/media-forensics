"""
Migration script: SQLite (backend/forensics.db) -> Supabase PostgreSQL.

Usage:
1. Fill in your Supabase DB password in .env (POSTGRES_PASSWORD=<password>)
2. Ensure DB_ENGINE=postgresql and POSTGRES_HOST=db.sfziovtrecmtzizpxiom.supabase.co in .env
3. Run: python migrate_to_supabase.py
"""

import os
import sqlite3
import sys

# Ensure backend directory is in python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

import database
from database import DB_FILE, get_db_connection, init_db


def migrate():
    print("=== Media Forensics: SQLite to Supabase PostgreSQL Migration ===")
    
    if not os.path.exists(DB_FILE):
        print(f"[-] SQLite database file not found at: {DB_FILE}")
        return

    # 1. Connect to SQLite
    print(f"[+] Connecting to source SQLite database ({DB_FILE})...")
    sqlite_conn = sqlite3.connect(DB_FILE)
    sqlite_conn.row_factory = sqlite3.Row
    sqlite_cur = sqlite_conn.cursor()

    # Read records from SQLite
    cases_rows = sqlite_cur.execute("SELECT * FROM cases").fetchall()
    media_rows = sqlite_cur.execute("SELECT * FROM media").fetchall()
    metadata_rows = sqlite_cur.execute("SELECT * FROM metadata").fetchall()
    detector_rows = sqlite_cur.execute("SELECT * FROM detector_results").fetchall()
    regions_rows = sqlite_cur.execute("SELECT * FROM regions").fetchall()

    print(f"    Found SQLite records:")
    print(f"    - Cases: {len(cases_rows)}")
    print(f"    - Media: {len(media_rows)}")
    print(f"    - Metadata: {len(metadata_rows)}")
    print(f"    - Detector Results: {len(detector_rows)}")
    print(f"    - Regions: {len(regions_rows)}")

    # 2. Check Postgres config
    if not database.is_postgres_configured():
        print("\n[-] PostgreSQL is not configured in environment!")
        print("Please ensure your .env file has DB_ENGINE=postgresql and POSTGRES_HOST set.")
        return

    print(f"\n[+] Connecting to target PostgreSQL ({os.getenv('POSTGRES_HOST')})...")
    try:
        pg_conn, is_pg = get_db_connection()
        if not is_pg:
            print("[-] Could not establish PostgreSQL connection. Check credentials in .env.")
            return
    except Exception as e:
        print(f"[-] Connection failed: {e}")
        return

    # 3. Ensure target tables exist
    print("[+] Initializing database tables on Supabase PostgreSQL...")
    init_db()

    pg_cur = pg_conn.cursor()

    try:
        # 4. Migrate Cases
        print("[+] Migrating 'cases'...")
        for r in cases_rows:
            pg_cur.execute(
                """
                INSERT INTO cases (id, created_at, file_hash, verdict, ai_likelihood, confidence, editing_likelihood, summary, processing_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    file_hash = EXCLUDED.file_hash,
                    verdict = EXCLUDED.verdict,
                    ai_likelihood = EXCLUDED.ai_likelihood,
                    confidence = EXCLUDED.confidence,
                    editing_likelihood = EXCLUDED.editing_likelihood,
                    summary = EXCLUDED.summary,
                    processing_time = EXCLUDED.processing_time;
                """,
                (
                    r["id"], r["created_at"], r["file_hash"], r["verdict"],
                    r["ai_likelihood"], r["confidence"], r["editing_likelihood"],
                    r["summary"], r["processing_time"]
                )
            )

        # 5. Migrate Media
        print("[+] Migrating 'media'...")
        for r in media_rows:
            pg_cur.execute(
                """
                INSERT INTO media (id, case_id, filename, format, width, height, sha256)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    case_id = EXCLUDED.case_id,
                    filename = EXCLUDED.filename,
                    format = EXCLUDED.format,
                    width = EXCLUDED.width,
                    height = EXCLUDED.height,
                    sha256 = EXCLUDED.sha256;
                """,
                (r["id"], r["case_id"], r["filename"], r["format"], r["width"], r["height"], r["sha256"])
            )

        # 6. Migrate Metadata
        print("[+] Migrating 'metadata'...")
        for r in metadata_rows:
            pg_cur.execute(
                """
                INSERT INTO metadata (media_id, camera, lens, gps, timestamp, software)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (media_id) DO UPDATE SET
                    camera = EXCLUDED.camera,
                    lens = EXCLUDED.lens,
                    gps = EXCLUDED.gps,
                    timestamp = EXCLUDED.timestamp,
                    software = EXCLUDED.software;
                """,
                (r["media_id"], r["camera"], r["lens"], r["gps"], r["timestamp"], r["software"])
            )

        # 7. Migrate Detector Results
        print("[+] Migrating 'detector_results'...")
        for r in detector_rows:
            pg_cur.execute(
                """
                INSERT INTO detector_results (id, media_id, detector, finding, description, severity, score, confidence, findings)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    media_id = EXCLUDED.media_id,
                    detector = EXCLUDED.detector,
                    finding = EXCLUDED.finding,
                    description = EXCLUDED.description,
                    severity = EXCLUDED.severity,
                    score = EXCLUDED.score,
                    confidence = EXCLUDED.confidence,
                    findings = EXCLUDED.findings;
                """,
                (
                    r["id"], r["media_id"], r["detector"], r["finding"],
                    r["description"], r["severity"], r["score"], r["confidence"],
                    r["findings"]
                )
            )

        # 8. Migrate Regions
        print("[+] Migrating 'regions'...")
        for r in regions_rows:
            pg_cur.execute(
                """
                INSERT INTO regions (id, media_id, x, y, width, height, suspicion_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    media_id = EXCLUDED.media_id,
                    x = EXCLUDED.x,
                    y = EXCLUDED.y,
                    width = EXCLUDED.width,
                    height = EXCLUDED.height,
                    suspicion_score = EXCLUDED.suspicion_score;
                """,
                (r["id"], r["media_id"], r["x"], r["y"], r["width"], r["height"], r["suspicion_score"])
            )

        # 9. Sync PostgreSQL Sequences for SERIAL auto-increment columns
        print("[+] Synchronizing PostgreSQL sequences...")
        pg_cur.execute("SELECT setval(pg_get_serial_sequence('media', 'id'), COALESCE((SELECT MAX(id) FROM media), 1));")
        pg_cur.execute("SELECT setval(pg_get_serial_sequence('detector_results', 'id'), COALESCE((SELECT MAX(id) FROM detector_results), 1));")
        pg_cur.execute("SELECT setval(pg_get_serial_sequence('regions', 'id'), COALESCE((SELECT MAX(id) FROM regions), 1));")

        pg_conn.commit()
        print("\n[✓] SUCCESS: All data successfully migrated to Supabase PostgreSQL!")
    except Exception as e:
        pg_conn.rollback()
        print(f"\n[-] ERROR during data migration: {e}")
    finally:
        pg_cur.close()
        pg_conn.close()
        sqlite_conn.close()


if __name__ == "__main__":
    migrate()
