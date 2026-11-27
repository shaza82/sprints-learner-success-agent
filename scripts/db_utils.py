"""Database connection + CSV loading helpers (kept separate from model and NLP code)."""
import csv
import sqlite3
from pathlib import Path

COLUMNS = ["learner_id", "cohort_city", "week_1_quiz", "week_2_quiz", "week_3_quiz",
           "week_4_quiz", "week_5_quiz", "project_score", "forum_feedback_text", "dropped_out"]


def load_learner_rows(csv_path):
    """Read the learner CSV defensively.

    Returns (rows, rejected). A row with one surplus empty field (as in LRN-1008 and
    LRN-1023 of the starter file) is repaired; any other malformed row is reported, not crashed on.
    """
    rows, rejected = [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for line_no, rec in enumerate(reader, start=2):
            try:
                if len(rec) == len(COLUMNS) + 1 and rec[-3] == "":
                    rec = rec[:-3] + rec[-2:]          # drop the surplus empty field before the text
                if len(rec) != len(COLUMNS):
                    raise ValueError(f"expected {len(COLUMNS)} fields, got {len(rec)}")
                row = dict(zip(COLUMNS, rec))
                row["dropped_out"] = row["dropped_out"].strip().lower() == "true"
                rows.append(row)
            except ValueError as err:
                rejected.append((line_no, str(err)))
    return rows, rejected


def get_connection(db_path):
    """Open a SQLite connection with foreign keys enforced (referential integrity)."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def run_sql_file(conn, sql_path):
    conn.executescript(Path(sql_path).read_text(encoding="utf-8"))
    conn.commit()


def fetch_learner_rows(conn):
    """Rebuild one wide row per learner from the star-style relational tables (SQL pivot)."""
    sql = """
    SELECT l.learner_id, c.cohort_city, c.governorate,
           MAX(CASE WHEN m.week_number = 1 THEN g.quiz_score END) AS week_1_quiz,
           MAX(CASE WHEN m.week_number = 2 THEN g.quiz_score END) AS week_2_quiz,
           MAX(CASE WHEN m.week_number = 3 THEN g.quiz_score END) AS week_3_quiz,
           MAX(CASE WHEN m.week_number = 4 THEN g.quiz_score END) AS week_4_quiz,
           MAX(CASE WHEN m.week_number = 5 THEN g.quiz_score END) AS week_5_quiz,
           l.project_score, l.dropped_out,
           (SELECT feedback_text FROM support_tickets t WHERE t.learner_id = l.learner_id LIMIT 1)
               AS forum_feedback_text
    FROM learners l
    JOIN cohorts c ON c.cohort_id = l.cohort_id
    JOIN grades g ON g.learner_id = l.learner_id
    JOIN course_modules m ON m.module_id = g.module_id
    GROUP BY l.learner_id ORDER BY l.learner_id
    """
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]
