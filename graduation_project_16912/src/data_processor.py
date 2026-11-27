"""Sprints Learner Progression & Employment Analytics - ETL pipeline.

Extracts the raw LMS export, cleans it with plain-Python data structures
(lists, dicts, sets, tuples only - no third-party analytical libraries),
scores every learner with a weighted Employer Readiness Score and loads the
result into a SQLite star schema with enforced referential integrity.

Run:  python src/data_processor.py [raw_csv] [sqlite_db]
"""
import csv
import os
import re
import sqlite3
import sys
from datetime import date

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
WORD_NUMBERS = {  # tiny lookup used to rescue scores typed as words
    "zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100,
}
NULL_TOKENS = {"", "n/a", "na", "none", "null", "nan", "-"}
VALID_STATUSES = {"matched", "pending", "unmatched", "dropped out"}

# Readiness weights (must sum to 1.0).
W_ASSIGNMENT, W_QUIZ, W_ATTENDANCE, W_ENGAGEMENT = 0.40, 0.30, 0.20, 0.10
ENGAGEMENT_TARGET_MIN = 1500.0  # minutes that earn the full engagement score
STUDY_GROUPS = 4                # learners are bucketed with the modulus operator


# --------------------------------------------------------------------------
# Base class + polymorphic subclass
# --------------------------------------------------------------------------
class DataProcessor:
    """Abstract base class: every processor must implement clean_record."""

    def clean_record(self, record):
        """Clean one raw record (dict) and return a cleaned dict or None.

        Stub method kept for the architectural design phase; subclasses
        override it with source specific logic.
        """
        pass  # placeholder - intentionally empty in the base class

    def process(self, records):
        """Run clean_record over every record, skipping rejected ones."""
        cleaned, rejected = [], []
        for number, record in enumerate(records, start=2):  # row 1 = header
            try:
                result = self.clean_record(record)  # polymorphic call
                if result is None:
                    rejected.append((number, "rejected by clean_record"))
                else:
                    cleaned.append(result)
            except (ValueError, KeyError, TypeError) as exc:
                # malformed row: log it and carry on instead of crashing
                rejected.append((number, "%s: %s" % (type(exc).__name__, exc)))
        return cleaned, rejected


class LMSDataProcessor(DataProcessor):
    """Cleaning rules specific to the Sprints LMS log export."""

    # ---- small parsing helpers ------------------------------------------
    @staticmethod
    def _is_null(text):
        """Return True when text represents a missing value."""
        return text is None or text.strip().lower() in NULL_TOKENS

    def parse_score(self, text):
        """Parse a 0-100 score; handles %, decimal comma and number words.

        Returns (value or None, note or None). Values above 100 are capped
        to 100 and negative values become missing.
        """
        if self._is_null(text):
            return None, None
        raw = text.strip().lower().replace("%", "")
        if raw in WORD_NUMBERS:                      # "Eighty" -> 80
            value, note = float(WORD_NUMBERS[raw]), "word_number"
        else:
            value = float(raw.replace(",", "."))      # "8,5" -> 8.5
            note = "decimal_comma" if "," in text else None
            if "%" in text:
                note = "percent_sign"
        if value < 0:
            return None, "negative_score"
        if 0 < value <= 10 and note == "decimal_comma":
            # "8,5" on a 0-100 scale is read as 85 (out of 10 -> x10)
            value, note = value * 10, "decimal_comma_x10"
        if value > 100:
            return 100.0, "capped_at_100"
        return float(value), note

    def parse_attendance(self, text):
        """Parse attendance into a 0..1 ratio ('98%', '95/100', '0.9')."""
        if self._is_null(text):
            return None
        raw = text.strip()
        if "/" in raw:                                 # "95/100"
            top, bottom = raw.split("/", 1)
            value = float(top) / float(bottom)
        elif raw.endswith("%"):
            value = float(raw[:-1]) / 100.0
        else:
            value = float(raw)
        return min(max(value, 0.0), 1.0)

    def parse_minutes(self, text):
        """Parse platform engagement into minutes ('15 hrs', '1.2k mins')."""
        if self._is_null(text):
            return None
        raw = text.strip().lower()
        match = re.match(r"^(-?[\d.]+)\s*(k)?\s*(hrs?|hours?|mins?|minutes?)?$", raw)
        if not match:
            raise ValueError("unreadable engagement value %r" % text)
        value = float(match.group(1))
        if match.group(2):                             # "1.2k" -> 1200
            value *= 1000.0
        if match.group(3) and match.group(3).startswith("h"):
            value *= 60.0                              # hours -> minutes
        return value if value >= 0 else None           # negative = sensor error

    @staticmethod
    def normalise_cohort(text):
        """Canonical cohort id: 'cairo-data-01' -> 'Cairo_Data_01'."""
        parts = [p for p in re.split(r"[\s_\-]+", text.strip()) if p]
        if len(parts) != 3:
            raise ValueError("bad cohort id %r" % text)
        return "%s_%s_%02d" % (parts[0].capitalize(), parts[1].capitalize(), int(parts[2]))

    @staticmethod
    def parse_match(text):
        """Split 'Matched, STC' into ('Matched', 'STC'); blanks -> Unknown."""
        if text is None or text.strip().lower() in ("", "tbd"):
            return "Unknown", None
        head, _, tail = text.partition(",")
        status = head.strip().title()
        if status.lower() not in VALID_STATUSES:
            return "Unknown", None
        return status, (tail.strip() or None)

    # ---- the polymorphic override ---------------------------------------
    def clean_record(self, record):
        """Override of DataProcessor.clean_record for the LMS log layout."""
        learner_id = (record.get("learner_id") or "").strip()
        if not learner_id:                       # no key -> would be orphaned
            return None
        cohort_id = self.normalise_cohort(record["cohort_id"])
        assignment, a_note = self.parse_score(record.get("assignment_score"))
        quiz, q_note = self.parse_score(record.get("quiz_score"))
        status, employer = self.parse_match(record.get("employer_match_status"))
        notes = [n for n in (a_note, q_note) if n]
        return {
            "learner_id": learner_id,
            "cohort_id": cohort_id,
            "city": cohort_id.split("_")[0],
            "assignment_score": assignment,
            "quiz_score": quiz,
            "attendance_rate": self.parse_attendance(record.get("attendance_rate")),
            "engagement_minutes": self.parse_minutes(record.get("platform_engagement_time")),
            "match_status": status,
            "employer": employer,
            "dq_notes": ";".join(notes),
        }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def keep_best_attempt(records):
    """Resolve retakes: for duplicated learners the higher score overrides.

    Scores are compared field by field so a retake can only improve a result.
    """
    best = {}  # learner_id -> record
    for rec in records:
        current = best.get(rec["learner_id"])
        if current is None:
            best[rec["learner_id"]] = dict(rec)
            continue
        for field in ("assignment_score", "quiz_score"):
            old, new = current[field], rec[field]
            if new is not None and (old is None or new > old):
                current[field] = new   # override the original with the higher value
    return list(best.values())


def readiness_score(rec):
    """Weighted Employer Readiness Score on a 0-100 scale (float).

    score = 0.40*assignment + 0.30*quiz + 0.20*attendance*100
            + 0.10*min(engagement / 1500, 1)*100
    Components that are missing are dropped and the remaining weights are
    re-normalised so a learner is not punished for absent data.
    """
    parts = (
        (W_ASSIGNMENT, rec["assignment_score"]),
        (W_QUIZ, rec["quiz_score"]),
        (W_ATTENDANCE, None if rec["attendance_rate"] is None else rec["attendance_rate"] * 100.0),
        (W_ENGAGEMENT, None if rec["engagement_minutes"] is None
         else min(rec["engagement_minutes"] / ENGAGEMENT_TARGET_MIN, 1.0) * 100.0),
    )
    present = [(w, v) for (w, v) in parts if v is not None]
    if not present:
        return None
    total_weight = sum(w for (w, _) in present)
    # parentheses force the weighted sum to be evaluated before the division
    return float((sum(w * v for (w, v) in present)) / total_weight)


def study_group(learner_id):
    """Bucket learners into study groups with the modulus operator."""
    number = int(re.sub(r"\D", "", learner_id))
    return (number % STUDY_GROUPS) + 1


# --------------------------------------------------------------------------
# Star-schema loader
# --------------------------------------------------------------------------
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE dim_cohort (
    cohort_key INTEGER PRIMARY KEY,
    cohort_id  TEXT NOT NULL UNIQUE,
    city       TEXT NOT NULL CHECK (city IN ('Cairo','Riyadh')),
    track      TEXT NOT NULL,
    region     TEXT NOT NULL
);
CREATE TABLE dim_date (
    date_key   INTEGER PRIMARY KEY,           -- yyyymmdd
    full_date  TEXT NOT NULL,
    year       INTEGER NOT NULL,
    quarter    INTEGER NOT NULL,
    month      INTEGER NOT NULL,
    month_name TEXT NOT NULL
);
CREATE TABLE dim_assignment_type (
    type_key  INTEGER PRIMARY KEY,
    type_name TEXT NOT NULL UNIQUE,
    weight    REAL NOT NULL
);
CREATE TABLE dim_learner (
    learner_key  INTEGER PRIMARY KEY,
    learner_id   TEXT NOT NULL UNIQUE,
    match_status TEXT NOT NULL,
    employer     TEXT,
    study_group  INTEGER NOT NULL
);
CREATE TABLE fact_learner_performance (
    fact_id            INTEGER PRIMARY KEY,
    learner_key        INTEGER NOT NULL REFERENCES dim_learner(learner_key),
    cohort_key         INTEGER NOT NULL REFERENCES dim_cohort(cohort_key),
    date_key           INTEGER NOT NULL REFERENCES dim_date(date_key),
    type_key           INTEGER NOT NULL REFERENCES dim_assignment_type(type_key),
    score              REAL CHECK (score IS NULL OR (score >= 0 AND score <= 100)),
    attendance_rate    REAL CHECK (attendance_rate IS NULL OR (attendance_rate >= 0 AND attendance_rate <= 1)),
    engagement_minutes REAL CHECK (engagement_minutes IS NULL OR engagement_minutes >= 0),
    readiness_score    REAL,
    UNIQUE (learner_key, type_key)
);
CREATE INDEX ix_fact_cohort ON fact_learner_performance(cohort_key);
"""


class SqliteLoader:
    """Creates the star schema and inserts cleaned rows one by one."""

    def __init__(self, db_path):
        """Store the database path; the connection is opened in load()."""
        self.db_path = db_path
        self.conn = None

    def load(self, records, snapshot=None):
        """Create tables, insert every record row-by-row and commit."""
        snapshot = snapshot or date(2026, 11, 27)
        if os.path.exists(self.db_path):
            os.remove(self.db_path)                    # idempotent rebuild
        self.conn = sqlite3.connect(self.db_path)      # establish connection
        try:
            self.conn.executescript(SCHEMA)
            cur = self.conn.cursor()
            date_key = int(snapshot.strftime("%Y%m%d"))
            cur.execute("INSERT INTO dim_date VALUES (?,?,?,?,?,?)", (
                date_key, snapshot.isoformat(), snapshot.year,
                (snapshot.month - 1) // 3 + 1, snapshot.month, snapshot.strftime("%B")))
            for key, (name, weight) in enumerate(
                    (("Assignment", W_ASSIGNMENT), ("Quiz", W_QUIZ)), start=1):
                cur.execute("INSERT INTO dim_assignment_type VALUES (?,?,?)", (key, name, weight))
            cohort_keys, learner_keys = {}, {}
            for rec in sorted(records, key=lambda r: r["learner_id"]):
                if rec["cohort_id"] not in cohort_keys:
                    _, track, _n = rec["cohort_id"].split("_")
                    region = "Egypt" if rec["city"] == "Cairo" else "KSA"
                    cur.execute("INSERT INTO dim_cohort(cohort_id,city,track,region) VALUES (?,?,?,?)",
                                (rec["cohort_id"], rec["city"], track, region))
                    cohort_keys[rec["cohort_id"]] = cur.lastrowid
                cur.execute("INSERT INTO dim_learner(learner_id,match_status,employer,study_group) "
                            "VALUES (?,?,?,?)", (rec["learner_id"], rec["match_status"],
                                                 rec["employer"], study_group(rec["learner_id"])))
                learner_keys[rec["learner_id"]] = cur.lastrowid
                score = readiness_score(rec)
                for type_key, field in ((1, "assignment_score"), (2, "quiz_score")):
                    cur.execute(  # one fact row per learner x assessment type
                        "INSERT INTO fact_learner_performance(learner_key,cohort_key,date_key,type_key,"
                        "score,attendance_rate,engagement_minutes,readiness_score) VALUES (?,?,?,?,?,?,?,?)",
                        (learner_keys[rec["learner_id"]], cohort_keys[rec["cohort_id"]], date_key,
                         type_key, rec[field], rec["attendance_rate"], rec["engagement_minutes"], score))
            self.conn.commit()                         # finalise the transaction
        except sqlite3.Error:
            self.conn.rollback()                       # never leave half a load
            raise
        finally:
            self.conn.close()

    def verify(self):
        """Return the list of foreign-key violations (must be empty)."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            return conn.execute("PRAGMA foreign_key_check").fetchall()
        finally:
            conn.close()


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def read_csv_rows(path):
    """Read the raw CSV into a list of dicts using the csv standard module."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run(raw_csv, db_path):
    """Full pipeline: extract -> clean -> score -> load -> verify."""
    rows = read_csv_rows(raw_csv)
    cleaned, rejected = LMSDataProcessor().process(rows)
    cleaned = keep_best_attempt(cleaned)
    SqliteLoader(db_path).load(cleaned)
    violations = SqliteLoader(db_path).verify()
    print("raw rows      :", len(rows))
    print("loaded learners:", len(cleaned))
    print("rejected rows :", rejected)
    print("FK violations :", violations)
    return cleaned, rejected, violations


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    run(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "data", "sprints_raw_learner_logs.csv"),
        sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "data", "sprints_analytics.db"))
