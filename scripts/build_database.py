"""Create the SQLite database from schema + CSV and run the analytical queries."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from db_utils import get_connection, load_learner_rows

ROOT = Path(__file__).resolve().parent.parent
GOVERNORATE = {"Cairo": "Cairo", "Alexandria": "Alexandria", "Giza": "Giza", "Mansoura": "Dakahlia",
               "Assiut": "Assiut", "Tanta": "Gharbia", "Ismailia": "Ismailia", "Port Said": "Port Said",
               "Aswan": "Aswan", "Suez": "Suez", "Minya": "Minya", "Fayoum": "Fayoum"}
MODULES = ["Practical Data Analytics", "Intro to Machine Learning", "Deep Learning",
           "Sequence Models", "NLP & Generative AI"]


def to_float(x):
    return float(x) if x not in ("", None) else None


def build(db_path=ROOT / "data" / "sprints_analytics.db"):
    rows, rejected = load_learner_rows(ROOT / "data" / "sprints_learner_data.csv")
    Path(db_path).unlink(missing_ok=True)
    conn = get_connection(db_path)
    sql = (ROOT / "database" / "setup_and_queries.sql").read_text(encoding="utf-8")
    conn.executescript(sql.split("-- Q1")[0])       # schema part only
    for i, city in enumerate(sorted({r["cohort_city"] for r in rows}), start=1):
        conn.execute("INSERT INTO cohorts VALUES (?,?,?)", (i, city, GOVERNORATE[city]))
    for i, name in enumerate(MODULES, start=1):
        conn.execute("INSERT INTO course_modules VALUES (?,?,?)", (i, i, name))
    cohort_id = dict(conn.execute("SELECT cohort_city, cohort_id FROM cohorts"))
    for r in rows:                                    # row-by-row inserts
        conn.execute("INSERT INTO learners VALUES (?,?,?,?)",
                     (r["learner_id"], cohort_id[r["cohort_city"]], to_float(r["project_score"]),
                      int(r["dropped_out"])))
        for w in range(1, 6):
            conn.execute("INSERT INTO grades (learner_id, module_id, quiz_score) VALUES (?,?,?)",
                         (r["learner_id"], w, to_float(r[f"week_{w}_quiz"])))
        conn.execute("INSERT INTO support_tickets (learner_id, feedback_text) VALUES (?,?)",
                     (r["learner_id"], r["forum_feedback_text"]))
    conn.commit()
    return conn, rejected


def run_queries(conn):
    sql = (ROOT / "database" / "setup_and_queries.sql").read_text(encoding="utf-8")
    results = {}
    for block in re.split(r"-- Q\d+:", sql)[1:]:
        name = re.search(r"-- name: (\w+)", block).group(1)
        query = block.split("\n", 2)[2]
        cur = conn.execute(query)
        results[name] = ([d[0] for d in cur.description], cur.fetchall())
    return results


if __name__ == "__main__":
    conn, rejected = build()
    print("rejected rows:", rejected)
    print("foreign_key_check:", conn.execute("PRAGMA foreign_key_check").fetchall())
    for name, (cols, data) in run_queries(conn).items():
        print(f"\n== {name} ({len(data)} rows)\n{cols}")
        for row in data[:8]:
            print(row)
