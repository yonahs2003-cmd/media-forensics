"""
Unit tests for the SQLite Database Persistence layer.

Run: python -m pytest tests/ -v
Or:  python tests/test_database.py    (standalone)
"""
import os
import sys
import tempfile
import sqlite3

# Allow running from project root or tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import database


class TestDatabase:
    def setup_method(self):
        # Create a temp file for testing
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        # Close the file descriptor so SQLite can open it
        os.close(self.db_fd)
        database.init_db(self.db_path)

    def teardown_method(self):
        # Delete the temp database file
        try:
            os.unlink(self.db_path)
        except OSError:
            pass

    def test_init_db_creates_tables(self):
        with sqlite3.connect(self.db_path) as conn:
            # Check table existence
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            table_names = {t[0] for t in tables}
            assert "cases" in table_names
            assert "media" in table_names
            assert "metadata" in table_names
            assert "detector_results" in table_names
            assert "regions" in table_names

    def test_save_and_retrieve_case_report(self):
        case_id = "MA-20260808-1234"
        sample_report = {
            "verdict": "likely_ai_generated",
            "ai_likelihood": 85.0,
            "confidence": 75.0,
            "editing_likelihood": 20.0,
            "summary": "This is a test case report.",
            "processing_time": 1.25,
            "evidence": [
                {
                    "detector": "metadata",
                    "finding": "file_info",
                    "description": "JPEG file info",
                    "severity": "low",
                    "confidence": 1.0,
                    "direction": "neutral",
                    "details": {
                        "filename": "test_photo.jpg",
                        "format": "JPEG",
                        "dimensions": "800x600",
                        "size_bytes": 123456,
                        "sha256": "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12",
                    },
                },
                {
                    "detector": "ela",
                    "finding": "error_level_hotspots",
                    "description": "ELA hotspots found",
                    "severity": "medium",
                    "confidence": 0.6,
                    "direction": "toward_ai",
                    "details": {
                        "hotspots": [
                            {"grid_x": 2, "grid_y": 3, "z_score": 2.5},
                            {"grid_x": 4, "grid_y": 5, "z_score": 1.9},
                        ]
                    },
                },
            ],
        }

        # Save to database
        database.save_case_report(case_id, sample_report, self.db_path)

        # 1. Verify case summary listing
        cases = database.list_cases(self.db_path)
        assert len(cases) == 1
        assert cases[0]["id"] == case_id
        assert cases[0]["filename"] == "test_photo.jpg"
        assert cases[0]["verdict"] == "likely_ai_generated"

        # 2. Verify case full retrieval
        retrieved = database.get_case_report(case_id, self.db_path)
        assert retrieved is not None
        assert retrieved["verdict"] == "likely_ai_generated"
        assert retrieved["ai_likelihood"] == 85.0
        assert retrieved["confidence"] == 75.0
        assert retrieved["editing_likelihood"] == 20.0
        assert retrieved["processing_time"] == 1.25
        assert len(retrieved["evidence"]) == 2

        # Verify evidence detail values
        ela_ev = [e for e in retrieved["evidence"] if e["detector"] == "ela"][0]
        assert ela_ev["direction"] == "toward_ai"
        assert ela_ev["confidence"] == 0.6
        assert len(ela_ev["details"]["hotspots"]) == 2

    def test_retrieve_nonexistent_case(self):
        retrieved = database.get_case_report("nonexistent_id", self.db_path)
        assert retrieved is None

    def test_delete_case(self):
        case_id = "MA-DELETE-TEST"
        sample_report = {
            "verdict": "likely_authentic",
            "ai_likelihood": 10.0,
            "confidence": 90.0,
            "editing_likelihood": 5.0,
            "summary": "This case will be deleted.",
            "processing_time": 0.5,
            "evidence": [
                {
                    "detector": "metadata",
                    "finding": "file_info",
                    "description": "File info",
                    "severity": "low",
                    "confidence": 1.0,
                    "direction": "neutral",
                    "details": {
                        "filename": "delete_me.jpg",
                        "format": "JPEG",
                        "dimensions": "100x100",
                        "sha256": "abcdef123456",
                    },
                }
            ],
        }

        # Save it
        database.save_case_report(case_id, sample_report, self.db_path)
        
        # Verify it exists
        assert len(database.list_cases(self.db_path)) == 1

        # Delete it
        assert database.delete_case(case_id, self.db_path) is True

        # Verify it is gone
        assert len(database.list_cases(self.db_path)) == 0
        assert database.get_case_report(case_id, self.db_path) is None

        # Verify deleting again returns False
        assert database.delete_case(case_id, self.db_path) is False

    def test_save_case_report_overwrite(self):
        case_id = "MA-OVERWRITE-TEST"
        sample_report = {
            "verdict": "likely_authentic",
            "ai_likelihood": 10.0,
            "confidence": 90.0,
            "editing_likelihood": 5.0,
            "summary": "First save.",
            "processing_time": 0.5,
            "evidence": [
                {
                    "detector": "metadata",
                    "finding": "file_info",
                    "description": "File info",
                    "severity": "low",
                    "confidence": 1.0,
                    "direction": "neutral",
                    "details": {
                        "filename": "photo1.jpg",
                        "format": "JPEG",
                        "dimensions": "100x100",
                        "sha256": "abcdef123456",
                    },
                }
            ],
        }
        # Save it first time
        database.save_case_report(case_id, sample_report, self.db_path)
        
        # Save it second time
        sample_report["summary"] = "Second save."
        database.save_case_report(case_id, sample_report, self.db_path)
        
        # Check that we only have 1 media row referencing this case
        with sqlite3.connect(self.db_path) as conn:
            media_count = conn.execute(
                "SELECT COUNT(*) FROM media WHERE case_id = ?", (case_id,)
            ).fetchone()[0]
            assert media_count == 1, f"Expected 1 media row, found {media_count}"
            
            case_count = conn.execute(
                "SELECT COUNT(*) FROM cases WHERE id = ?", (case_id,)
            ).fetchone()[0]
            assert case_count == 1

    def test_get_case_id_by_sha256(self):
        case_id = "MA-HASH-TEST"
        file_hash = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
        sample_report = {
            "verdict": "likely_authentic",
            "ai_likelihood": 10.0,
            "confidence": 90.0,
            "editing_likelihood": 5.0,
            "summary": "Hash retrieval test.",
            "processing_time": 0.5,
            "evidence": [
                {
                    "detector": "metadata",
                    "finding": "file_info",
                    "description": "File info",
                    "severity": "low",
                    "confidence": 1.0,
                    "direction": "neutral",
                    "details": {
                        "filename": "hash_test.jpg",
                        "format": "JPEG",
                        "dimensions": "100x100",
                        "sha256": file_hash,
                    },
                }
            ],
        }
        database.save_case_report(case_id, sample_report, self.db_path)
        
        # Verify SHA-256 match retrieves correct case ID
        matched_id = database.get_case_id_by_sha256(file_hash, self.db_path)
        assert matched_id == case_id
        
        # Verify nonexistent SHA-256 returns None
        nonexistent = database.get_case_id_by_sha256("ffff" * 16, self.db_path)
        assert nonexistent is None


if __name__ == "__main__":
    import traceback
    passed = 0
    failed = 0
    errors = []

    instance = TestDatabase()
    for method_name in sorted(dir(instance)):
        if not method_name.startswith("test_"):
            continue
        instance.setup_method()
        try:
            getattr(instance, method_name)()
            passed += 1
            print(f"  PASS TestDatabase.{method_name}")
        except Exception as e:
            failed += 1
            errors.append((method_name, e))
            print(f"  FAIL TestDatabase.{method_name}: {e}")
        finally:
            instance.teardown_method()

    print(f"\n{'='*50}")
    print(f"Passed: {passed}  |  Failed: {failed}")
    if errors:
        print("\nFailures:")
        for name, e in errors:
            print(f"  {name}:")
            traceback.print_exception(type(e), e, e.__traceback__)
