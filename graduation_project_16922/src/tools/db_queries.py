"""SQLite access for the Advisor's ReAct agent (Sprint 1: custom SQL tool).

``build_database`` loads ``data/sprints_learner_db.csv`` into SQLite, and
``lookup_learner`` is the LangChain tool the agent calls. The tool is deliberately
narrow: one parameterised SELECT keyed by learner id, so the model can never write
raw SQL. Any failure is converted into an "Unable to verify" message.
"""
import csv
import sqlite3
from pathlib import Path
from typing import Any, Dict

from langchain_core.tools import tool

from ..config import CSV_PATH, SQLITE_PATH, UNABLE_TO_VERIFY


class DatabaseUnavailable(RuntimeError):
    """Raised when the learner database cannot be opened or queried."""


def build_database(csv_path: Path = CSV_PATH, db_path: Path = SQLITE_PATH) -> int:
    """Create the ``learners`` table from the CSV export and return the row count."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con, open(csv_path, newline="", encoding="utf-8") as fh:
        con.execute("DROP TABLE IF EXISTS learners")
        con.execute("""CREATE TABLE learners (
            learner_id TEXT PRIMARY KEY, name TEXT, bootcamp_track TEXT, completed_modules INTEGER,
            python_assignment_score INTEGER, target_salary_egp INTEGER, preferred_employers TEXT,
            readiness_status TEXT)""")
        rows = [(r["learner_id"], r["name"], r["bootcamp_track"], int(r["completed_modules"]),
                 int(r["python_assignment_score"]), int(r["target_salary_egp"]), r["preferred_employers"],
                 r["readiness_status"]) for r in csv.DictReader(fh)]
        con.executemany("INSERT INTO learners VALUES (?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def fetch_learner(learner_id: str, db_path: Path = None) -> Dict[str, Any]:
    """Return one learner row as a dict, or raise ``DatabaseUnavailable`` / ``KeyError``."""
    db_path = db_path or SQLITE_PATH  # module global, so tests can point it elsewhere
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM learners WHERE learner_id = ?", (learner_id,)).fetchone()
    except sqlite3.Error as exc:
        raise DatabaseUnavailable(str(exc)) from exc
    if row is None:
        raise KeyError(learner_id)
    return dict(row)


@tool
def lookup_learner(learner_id: str) -> str:
    """Look up a Sprints learner by id (for example SPR-1002).

    Returns completed modules, the python assignment score, the target salary in EGP,
    preferred Egyptian employers and the readiness status. Use it whenever an answer
    depends on a specific student's progress. Part of the Sprint 1 ReAct SQL tool.
    """
    try:
        r = fetch_learner(learner_id.strip().upper())
        return (f"learner_id={r['learner_id']}; name={r['name']}; track={r['bootcamp_track']}; "
                f"completed_modules={r['completed_modules']}; python_score={r['python_assignment_score']}; "
                f"target_salary_egp={r['target_salary_egp']}; preferred_employers={r['preferred_employers']}; "
                f"readiness={r['readiness_status']}")
    except KeyError:
        return f"{UNABLE_TO_VERIFY}: no learner with id {learner_id}."
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return f"{UNABLE_TO_VERIFY}: learner database error ({exc})."


def parse_record(text: str) -> Dict[str, Any]:
    """Turn the ``key=value; key=value`` tool output back into a dict (empty if unverifiable)."""
    if text.startswith(UNABLE_TO_VERIFY) or "=" not in text:
        return {}
    out: Dict[str, Any] = {}
    for part in text.split("; "):
        k, _, v = part.partition("=")
        out[k.strip()] = int(v) if v.isdigit() else v
    return out
