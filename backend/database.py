"""
Database Persistence layer (SQLite and PostgreSQL).

Implements the database schema defined in the project plan, section 22:
- cases: id, created_at, file_hash, verdict, ai_likelihood, confidence, editing_likelihood, summary, processing_time
- media: id, case_id, filename, format, width, height, sha256
- metadata: media_id, camera, lens, gps, timestamp, software
- detector_results: media_id, detector, finding, description, severity, score, confidence, findings (JSON serialized findings/details)
- regions: media_id, x, y, width, height, suspicion_score
"""

import json
import os
import sqlite3
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

try:
    import psycopg2
except ImportError:
    psycopg2 = None

DB_FILE = os.getenv("DB_PATH", os.path.join(os.path.dirname(__file__), "forensics.db"))


def is_postgres_configured() -> bool:
    """Returns True if database engine is forced to postgres or if connection params are in env."""
    engine = os.getenv("DB_ENGINE", "").lower()
    if engine in ("postgresql", "postgres", "supabase"):
        return True
    if engine == "sqlite":
        return False
    return bool(os.getenv("POSTGRES_HOST") or os.getenv("POSTGRES_DB"))


def get_db_connection(db_path: str = DB_FILE) -> tuple[Any, bool]:
    """
    Connect to PostgreSQL if configured, otherwise connect to SQLite.
    Returns (connection, is_postgres).
    """
    if is_postgres_configured():
        if psycopg2 is None:
            warnings.warn("psycopg2 is not installed, falling back to SQLite.")
        else:
            try:
                user = os.getenv("POSTGRES_USER", "postgres")
                password = os.getenv("POSTGRES_PASSWORD", "postgres")
                host = os.getenv("POSTGRES_HOST", "localhost")
                port = os.getenv("POSTGRES_PORT", "5432")
                db_name = os.getenv("POSTGRES_DB", "media_forensics")
                sslmode = os.getenv("POSTGRES_SSLMODE", "require" if ("supabase" in host.lower() or "pooler" in host.lower()) else "prefer")

                conn = psycopg2.connect(
                    dbname=db_name,
                    user=user,
                    password=password,
                    host=host,
                    port=port,
                    sslmode=sslmode
                )
                return conn, True
            except Exception as e:
                warnings.warn(
                    f"Failed to connect to PostgreSQL ({e}). Falling back to SQLite."
                )

    # SQLite fallback
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn, False


class DbSession:
    """
    Unified database session/cursor wrapper that abstracts:
    1. Parameter placeholders (%s in Postgres vs ? in SQLite)
    2. Dict-like row results mapping
    """

    def __init__(self, conn, is_postgres: bool = False):
        self.conn = conn
        self.is_postgres = is_postgres
        self.cursor = conn.cursor()

    def execute(self, query: str, params: tuple = None):
        if not self.is_postgres:
            # Convert %s placeholders to ? for SQLite
            query = query.replace("%s", "?")

        self.cursor.execute(query, params or ())
        return self

    def fetchone(self) -> Optional[dict]:
        row = self.cursor.fetchone()
        if row is None:
            return None
        if not self.is_postgres:
            return dict(row)
        # For Postgres, map description keys to row values
        columns = [col[0] for col in self.cursor.description]
        return dict(zip(columns, row))

    def fetchall(self) -> List[dict]:
        rows = self.cursor.fetchall()
        if not self.is_postgres:
            return [dict(r) for r in rows]
        columns = [col[0] for col in self.cursor.description]
        return [dict(zip(columns, r)) for r in rows]

    @property
    def lastrowid(self) -> Any:
        if self.is_postgres:
            raise NotImplementedError("Use RETURNING clause for PostgreSQL lastrowid")
        return self.cursor.lastrowid

    @property
    def rowcount(self) -> int:
        return self.cursor.rowcount

    def close(self):
        self.cursor.close()


@contextmanager
def db_session(db_path: str = DB_FILE):
    """Context manager to handle database connection, transaction lifecycle, and closure."""
    conn, is_postgres = get_db_connection(db_path)
    session = DbSession(conn, is_postgres)
    try:
        yield session
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        session.close()
        conn.close()


def init_db(db_path: str = DB_FILE):
    """Create tables if they do not exist, adapting schema types per database engine."""
    conn, is_postgres = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        if is_postgres:
            # Enable Foreign Keys in PostgreSQL (implicitly ON but good practice)
            cursor.execute("SET CONSTRAINTS ALL DEFERRED;")

            # 1. Cases Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    id VARCHAR(255) PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    file_hash VARCHAR(255),
                    verdict VARCHAR(255),
                    ai_likelihood REAL,
                    confidence REAL,
                    editing_likelihood REAL,
                    summary TEXT,
                    processing_time REAL
                );
            """)

            # 2. Media Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS media (
                    id SERIAL PRIMARY KEY,
                    case_id VARCHAR(255) REFERENCES cases(id) ON DELETE CASCADE,
                    filename VARCHAR(255),
                    format VARCHAR(50),
                    width INTEGER,
                    height INTEGER,
                    sha256 VARCHAR(255)
                );
            """)

            # 3. Metadata Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    media_id INTEGER PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
                    camera VARCHAR(255),
                    lens VARCHAR(255),
                    gps VARCHAR(255),
                    timestamp VARCHAR(255),
                    software VARCHAR(255)
                );
            """)

            # 4. Detector Results Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detector_results (
                    id SERIAL PRIMARY KEY,
                    media_id INTEGER REFERENCES media(id) ON DELETE CASCADE,
                    detector VARCHAR(255),
                    finding VARCHAR(255),
                    description TEXT,
                    severity VARCHAR(50),
                    score REAL,
                    confidence REAL,
                    findings TEXT
                );
            """)

            # 5. Regions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS regions (
                    id SERIAL PRIMARY KEY,
                    media_id INTEGER REFERENCES media(id) ON DELETE CASCADE,
                    x INTEGER,
                    y INTEGER,
                    width INTEGER,
                    height INTEGER,
                    suspicion_score REAL
                );
            """)

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_media_case_id ON media(case_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_detector_results_media_id ON detector_results(media_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_regions_media_id ON regions(media_id);")
        else:
            # SQLite Tables
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    id TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    file_hash TEXT,
                    verdict TEXT,
                    ai_likelihood REAL,
                    confidence REAL,
                    editing_likelihood REAL,
                    summary TEXT,
                    processing_time REAL
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS media (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT REFERENCES cases(id) ON DELETE CASCADE,
                    filename TEXT,
                    format TEXT,
                    width INTEGER,
                    height INTEGER,
                    sha256 TEXT
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    media_id INTEGER PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
                    camera TEXT,
                    lens TEXT,
                    gps TEXT,
                    timestamp TEXT,
                    software TEXT
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detector_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id INTEGER REFERENCES media(id) ON DELETE CASCADE,
                    detector TEXT,
                    finding TEXT,
                    description TEXT,
                    severity TEXT,
                    score REAL,
                    confidence REAL,
                    findings TEXT
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS regions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id INTEGER REFERENCES media(id) ON DELETE CASCADE,
                    x INTEGER,
                    y INTEGER,
                    width INTEGER,
                    height INTEGER,
                    suspicion_score REAL
                );
            """)

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_media_case_id ON media(case_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_detector_results_media_id ON detector_results(media_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_regions_media_id ON regions(media_id);")

        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cursor.close()
        conn.close()


def save_case_report(case_id: str, report_data: Dict[str, Any], db_path: str = DB_FILE):
    """Saves a full report data dictionary returned from aggregate/AnalyzeResponse into the DB."""
    evidence_list = report_data.get("evidence", [])

    file_info = {}
    exif = {}
    for ev in evidence_list:
        if ev.get("finding") == "file_info":
            file_info = ev.get("details", {})
        elif ev.get("finding") == "exif_dump":
            exif = ev.get("details", {}).get("exif", {})

    file_hash = file_info.get("sha256")
    filename = file_info.get("filename", "unknown")
    fmt = file_info.get("format", "unknown")

    width, height = 0, 0
    dims = file_info.get("dimensions", "")
    if "x" in dims:
        try:
            parts = dims.split("x")
            width, height = int(parts[0]), int(parts[1])
        except Exception:
            pass

    with db_session(db_path) as conn:
        # Save Case (ON CONFLICT DO UPDATE is supported by both Postgres and SQLite 3.24+)
        conn.execute(
            """
            INSERT INTO cases (
                id, file_hash, verdict, ai_likelihood, confidence,
                editing_likelihood, summary, processing_time
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                file_hash = EXCLUDED.file_hash,
                verdict = EXCLUDED.verdict,
                ai_likelihood = EXCLUDED.ai_likelihood,
                confidence = EXCLUDED.confidence,
                editing_likelihood = EXCLUDED.editing_likelihood,
                summary = EXCLUDED.summary,
                processing_time = EXCLUDED.processing_time
            """,
            (
                case_id,
                file_hash,
                report_data.get("verdict"),
                report_data.get("ai_likelihood"),
                report_data.get("confidence"),
                report_data.get("editing_likelihood"),
                report_data.get("summary"),
                report_data.get("processing_time"),
            ),
        )

        # Clear existing media records for this case before saving new ones
        conn.execute("DELETE FROM media WHERE case_id = %s", (case_id,))

        # Save Media
        if conn.is_postgres:
            cursor = conn.execute(
                """
                INSERT INTO media (case_id, filename, format, width, height, sha256)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING id
                """,
                (case_id, filename, fmt, width, height, file_hash),
            )
            media_id = cursor.fetchone()["id"]
        else:
            cursor = conn.execute(
                """
                INSERT INTO media (case_id, filename, format, width, height, sha256)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (case_id, filename, fmt, width, height, file_hash),
            )
            media_id = cursor.lastrowid

        # Save Metadata
        camera_make = exif.get("Make", "")
        camera_model = exif.get("Model", "")
        camera = f"{camera_make} {camera_model}".strip() or None
        lens = exif.get("LensModel") or exif.get("Lens")
        has_gps = any(k.startswith("GPS") for k in exif.keys())
        gps = "Present" if has_gps else None
        timestamp = exif.get("DateTimeOriginal") or exif.get("DateTime")
        software = exif.get("Software")

        conn.execute(
            """
            INSERT INTO metadata (media_id, camera, lens, gps, timestamp, software)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (media_id, camera, lens, gps, timestamp, software),
        )

        # Save Detector Results & Regions
        for ev in evidence_list:
            direction_val = 1.0 if ev.get("direction") == "toward_ai" else -1.0 if ev.get("direction") == "toward_real" else 0.0

            conn.execute(
                """
                INSERT INTO detector_results (
                    media_id, detector, finding, description, severity, score, confidence, findings
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    media_id,
                    ev.get("detector"),
                    ev.get("finding"),
                    ev.get("description"),
                    ev.get("severity"),
                    direction_val,
                    ev.get("confidence"),
                    json.dumps(ev.get("details", {})),
                ),
            )

            if ev.get("finding") == "error_level_hotspots" and "hotspots" in ev.get("details", {}):
                for h in ev["details"]["hotspots"]:
                    conn.execute(
                        """
                        INSERT INTO regions (media_id, x, y, width, height, suspicion_score)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (media_id, h.get("grid_x"), h.get("grid_y"), 1, 1, h.get("z_score")),
                    )


def list_cases(db_path: str = DB_FILE) -> List[Dict[str, Any]]:
    """Lists summary of all past cases (ordered by created_at DESC)."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.created_at, c.verdict, c.ai_likelihood, c.confidence, m.filename
            FROM cases c
            LEFT JOIN media m ON m.case_id = c.id
            ORDER BY c.created_at DESC
            """
        ).fetchall()
        
        results = []
        for r in rows:
            created_at = r.get("created_at")
            if hasattr(created_at, "isoformat"):
                created_at = created_at.isoformat()
            results.append({
                "id": r.get("id"),
                "created_at": created_at,
                "verdict": r.get("verdict"),
                "ai_likelihood": r.get("ai_likelihood"),
                "confidence": r.get("confidence"),
                "filename": r.get("filename"),
            })
        return results


def get_case_report(case_id: str, db_path: str = DB_FILE) -> Optional[Dict[str, Any]]:
    """Retrieves full case report structured exactly like the API response."""
    with db_session(db_path) as conn:
        case_row = conn.execute("SELECT * FROM cases WHERE id = %s", (case_id,)).fetchone()
        if not case_row:
            return None

        media_row = conn.execute("SELECT * FROM media WHERE case_id = %s", (case_id,)).fetchone()
        if not media_row:
            return None

        media_id = media_row["id"]
        evidence_rows = conn.execute(
            "SELECT * FROM detector_results WHERE media_id = %s", (media_id,)
        ).fetchall()

        evidence = []
        for r in evidence_rows:
            score_val = r.get("score")
            direction = "toward_ai" if score_val == 1.0 else "toward_real" if score_val == -1.0 else "neutral"
            
            findings_data = r.get("findings")
            if isinstance(findings_data, str):
                details = json.loads(findings_data or "{}")
            else:
                details = findings_data or {}

            evidence.append({
                "detector": r.get("detector"),
                "finding": r.get("finding"),
                "description": r.get("description"),
                "severity": r.get("severity"),
                "confidence": r.get("confidence"),
                "direction": direction,
                "details": details
            })

        # Generate timeline from the evidence list to match API expectations
        from evidence.aggregator import _build_timeline
        from detectors.base import Evidence
        
        # Reconstruct list of Evidence dataclass objects
        evidence_objs = []
        for e in evidence:
            evidence_objs.append(Evidence(
                detector=e["detector"],
                finding=e["finding"],
                description=e["description"],
                severity=e["severity"],
                confidence=e["confidence"],
                direction=e["direction"],
                details=e["details"]
            ))
        timeline = _build_timeline(evidence_objs)

        return {
            "case_id": case_id,
            "verdict": case_row.get("verdict"),
            "ai_likelihood": case_row.get("ai_likelihood"),
            "confidence": case_row.get("confidence"),
            "editing_likelihood": case_row.get("editing_likelihood"),
            "summary": case_row.get("summary"),
            "processing_time": case_row.get("processing_time"),
            "evidence": evidence,
            "timeline": timeline
        }


def delete_case(case_id: str, db_path: str = DB_FILE) -> bool:
    """Deletes a case from the database. Child tables cascade delete."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM cases WHERE id = %s", (case_id,))
        return cursor.rowcount > 0


def get_case_id_by_sha256(sha256: str, db_path: str = DB_FILE) -> Optional[str]:
    """Finds the case ID matching the given file SHA-256 hash (most recent first)."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT m.case_id 
            FROM media m 
            JOIN cases c ON m.case_id = c.id 
            WHERE m.sha256 = %s 
            ORDER BY c.created_at DESC 
            LIMIT 1
            """,
            (sha256,)
        ).fetchone()
        return row["case_id"] if row else None
