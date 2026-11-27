-- Sprints Learner Success: relational schema + analytical queries (SQLite)
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS support_tickets;
DROP TABLE IF EXISTS grades;
DROP TABLE IF EXISTS learners;
DROP TABLE IF EXISTS course_modules;
DROP TABLE IF EXISTS cohorts;

CREATE TABLE cohorts (
    cohort_id     INTEGER PRIMARY KEY,
    cohort_city   TEXT NOT NULL UNIQUE,
    governorate   TEXT NOT NULL
);

CREATE TABLE course_modules (
    module_id     INTEGER PRIMARY KEY,
    week_number   INTEGER NOT NULL UNIQUE CHECK (week_number BETWEEN 1 AND 5),
    module_name   TEXT NOT NULL
);

CREATE TABLE learners (
    learner_id    TEXT PRIMARY KEY,
    cohort_id     INTEGER NOT NULL REFERENCES cohorts(cohort_id),
    project_score REAL,                       -- NULL = not submitted / missing
    dropped_out   INTEGER NOT NULL CHECK (dropped_out IN (0, 1))
);

CREATE TABLE grades (
    grade_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id    TEXT    NOT NULL REFERENCES learners(learner_id),
    module_id     INTEGER NOT NULL REFERENCES course_modules(module_id),
    quiz_score    REAL,                       -- NULL = missing
    UNIQUE (learner_id, module_id)
);

CREATE TABLE support_tickets (
    ticket_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id    TEXT NOT NULL REFERENCES learners(learner_id),
    feedback_text TEXT NOT NULL
);

-- Q1: historical interaction log (one row per learner x module)
-- name: interaction_logs
SELECT l.learner_id, c.cohort_city, c.governorate, m.week_number, m.module_name,
       g.quiz_score, l.project_score, l.dropped_out
FROM grades g
JOIN learners l        ON l.learner_id = g.learner_id
JOIN cohorts c         ON c.cohort_id = l.cohort_id
JOIN course_modules m  ON m.module_id = g.module_id
ORDER BY l.learner_id, m.week_number;

-- Q2: drop-out rate per governorate
-- name: dropout_by_governorate
SELECT c.governorate, COUNT(*) AS learners, SUM(l.dropped_out) AS dropped,
       ROUND(100.0 * SUM(l.dropped_out) / COUNT(*), 1) AS dropout_pct
FROM learners l JOIN cohorts c ON c.cohort_id = l.cohort_id
GROUP BY c.governorate
ORDER BY dropout_pct DESC, learners DESC;

-- Q3: average quiz score per module and cohort timeline (week)
-- name: weekly_trend
SELECT m.week_number, ROUND(AVG(g.quiz_score), 1) AS avg_score,
       SUM(CASE WHEN g.quiz_score IS NULL THEN 1 ELSE 0 END) AS missing_quizzes
FROM grades g JOIN course_modules m ON m.module_id = g.module_id
GROUP BY m.week_number ORDER BY m.week_number;

-- Q4: learners showing early warning signs (avg score < 60 or 2+ missing quizzes)
-- name: early_warning
SELECT l.learner_id, c.cohort_city, ROUND(AVG(g.quiz_score), 1) AS avg_quiz,
       SUM(CASE WHEN g.quiz_score IS NULL THEN 1 ELSE 0 END) AS missing_quizzes
FROM learners l
JOIN cohorts c ON c.cohort_id = l.cohort_id
JOIN grades g  ON g.learner_id = l.learner_id
GROUP BY l.learner_id
HAVING avg_quiz < 60 OR missing_quizzes >= 2
ORDER BY avg_quiz;

-- Q5: support tickets per cohort city with drop-out outcome
-- name: tickets_by_city
SELECT c.cohort_city, COUNT(t.ticket_id) AS tickets, SUM(l.dropped_out) AS dropped
FROM support_tickets t
JOIN learners l ON l.learner_id = t.learner_id
JOIN cohorts c  ON c.cohort_id = l.cohort_id
GROUP BY c.cohort_city ORDER BY tickets DESC;
