-- Sprints Learner Progression & Employment Analytics - advanced SQL scripts
-- Run against data/sprints_analytics.db  (sqlite3 data/sprints_analytics.db < src/sql_queries.sql)
PRAGMA foreign_keys = ON;

-- Q1. Cohort health: joins fact + cohort + type, aggregates scores per cohort.
SELECT c.city, c.cohort_id,
       COUNT(DISTINCT f.learner_key)                          AS learners,
       ROUND(AVG(CASE WHEN t.type_name='Assignment' THEN f.score END), 1) AS avg_assignment,
       ROUND(AVG(CASE WHEN t.type_name='Quiz'       THEN f.score END), 1) AS avg_quiz,
       ROUND(AVG(f.attendance_rate) * 100, 1)                 AS avg_attendance_pct,
       ROUND(AVG(f.readiness_score), 1)                       AS avg_readiness
FROM fact_learner_performance f
JOIN dim_cohort          c ON c.cohort_key = f.cohort_key
JOIN dim_assignment_type t ON t.type_key   = f.type_key
GROUP BY c.city, c.cohort_id
ORDER BY c.city, c.cohort_id;

-- Q2. Learners AT RISK of dropping out in the current Cairo and Riyadh cohorts.
-- Risk = readiness < 70, OR attendance < 80 %, OR already flagged Dropped Out.
SELECT l.learner_id, c.city, c.cohort_id,
       ROUND(MAX(f.readiness_score), 1)      AS readiness,
       ROUND(MAX(f.attendance_rate) * 100,1) AS attendance_pct,
       ROUND(MAX(f.engagement_minutes), 0)   AS engagement_min,
       l.match_status
FROM fact_learner_performance f
JOIN dim_learner l ON l.learner_key = f.learner_key
JOIN dim_cohort  c ON c.cohort_key  = f.cohort_key
JOIN dim_date    d ON d.date_key    = f.date_key
WHERE c.city IN ('Cairo', 'Riyadh')
  AND d.year = (SELECT MAX(year) FROM dim_date)
GROUP BY l.learner_id, c.city, c.cohort_id, l.match_status
HAVING MAX(f.readiness_score) < 70
    OR MAX(f.attendance_rate) < 0.80
    OR l.match_status = 'Dropped Out'
ORDER BY readiness;

-- Q3. Employer placement funnel per city (derived table + conditional aggregation).
SELECT c.city,
       COUNT(*)                                                       AS learners,
       SUM(CASE WHEN l.match_status = 'Matched'   THEN 1 ELSE 0 END) AS matched,
       SUM(CASE WHEN l.match_status = 'Pending'   THEN 1 ELSE 0 END) AS pending,
       SUM(CASE WHEN l.match_status = 'Unmatched' THEN 1 ELSE 0 END) AS unmatched,
       ROUND(100.0 * SUM(CASE WHEN l.match_status = 'Matched' THEN 1 ELSE 0 END)
             / COUNT(*), 1)                                           AS placement_rate_pct
FROM (SELECT DISTINCT learner_key, cohort_key FROM fact_learner_performance) x
JOIN dim_learner l ON l.learner_key = x.learner_key
JOIN dim_cohort  c ON c.cohort_key  = x.cohort_key
GROUP BY c.city;

-- Q4. Top talent for hiring partners: ready (>= 90) learners not yet matched.
SELECT l.learner_id, c.cohort_id, ROUND(MAX(f.readiness_score), 1) AS readiness, l.match_status
FROM fact_learner_performance f
JOIN dim_learner l ON l.learner_key = f.learner_key
JOIN dim_cohort  c ON c.cohort_key  = f.cohort_key
GROUP BY l.learner_id, c.cohort_id, l.match_status
HAVING MAX(f.readiness_score) >= 90 AND l.match_status IN ('Pending', 'Unknown', 'Unmatched')
ORDER BY readiness DESC;

-- Q5. Study-group performance (groups were assigned with learner_id % 4).
SELECT l.study_group, COUNT(DISTINCT l.learner_key) AS learners,
       ROUND(AVG(f.readiness_score), 1) AS avg_readiness
FROM fact_learner_performance f
JOIN dim_learner l ON l.learner_key = f.learner_key
GROUP BY l.study_group ORDER BY l.study_group;

-- Q6. Data-integrity proof: orphaned fact rows (must return 0 rows).
SELECT f.fact_id FROM fact_learner_performance f
LEFT JOIN dim_learner l ON l.learner_key = f.learner_key
WHERE l.learner_key IS NULL;
