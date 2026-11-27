# Sprints Learner Progression & Employment Analytics System

Graduation project (Data Analysis - Intermediate). Raw LMS export -> Python cleaning -> SQLite star schema -> SQL insights -> Excel + Power BI reporting.

## Repository layout
```
src/data_processor.py        ETL: DataProcessor / LMSDataProcessor (polymorphism), scoring, sqlite3 loader
src/sql_queries.sql          advanced SQL (joins, aggregations, at-risk filter for Cairo & Riyadh)
data/sprints_raw_learner_logs.csv   raw starter file
data/sprints_analytics.db    cleaned SQLite star schema (foreign keys enforced)
dashboards/sprints_tactical_dashboard.xlsx   tactical Excel dashboard (conditional formatting, charts, Power Query M)
dashboards/powerbi/          Power BI model notes + measures.dax 
docs/sprints_methodology_report.pdf   methodology, ERD, insights
docs/sprints_final_presentation.pptx  9-slide management deck
docs/sprints_demo_walkthrough.mp4     ~5 min rendered walkthrough (captions, no voice-over)
docs/img/                    ERD and charts
tests/test_data_processor.py unit tests
docs/project_charter.md      one-page charter
```

## Run
```
python src/data_processor.py          # rebuilds data/sprints_analytics.db
python tests/test_data_processor.py   # unit tests
sqlite3 data/sprints_analytics.db < src/sql_queries.sql
```
Python 3.8+, standard library only (csv, re, sqlite3, datetime, os, sys).

## Requirement map
| Requirement | Where |
|---|---|
| OOP class with `def` / `self` | `DataProcessor`, `LMSDataProcessor`, `SqliteLoader` |
| try/except on malformed rows, `pass` stub | `DataProcessor.process`, `DataProcessor.clean_record` |
| Weighted score, precedence, modulus, float, retake override | `readiness_score`, `study_group`, `keep_best_attempt` |
| Polymorphism | `LMSDataProcessor.clean_record` overrides the base method |
| sqlite3 connect / create / row-by-row insert / commit | `SqliteLoader.load` |
| Star schema + ERD | `SCHEMA` in `data_processor.py`, `docs/img/erd.png`, report section 5 |
| Advanced SQL | `src/sql_queries.sql` |
| Excel: Power Query pivot/unpivot, conditional formatting, charts | `dashboards/sprints_tactical_dashboard.xlsx` |
| Power BI model, DAX (2+ calculated columns, 3+ measures), drill down | `dashboards/powerbi/` |
| Referential integrity | `PRAGMA foreign_keys=ON`, FK constraints, `PRAGMA foreign_key_check` = 0 rows |

## Honest status / limitations
- `dashboards/powerbi/sprints_executive_dashboard.pbix` was built in Power BI Desktop. The data source is `sprints_model_data.xlsx`, an export of the 5 star-schema tables from `sprints_analytics.db` (the SQLite ODBC driver was not available). It contains the 5 related tables, 3 calculated columns, 6 DAX measures, and 3 pages (MENA overview with Market > city > cohort drill-down, cohort health, learner profile with drill-through). Visuals are functional but plain (default theme, not styled with the brand colours).
- The Excel Power Query step is documented as M code (sheet `PowerQuery_M`) and the pivoted data is on `Cohort_Summary`; charts are standard Excel charts, not PivotCharts.
- The starter CSV has 28 rows (the kickoff deck mentions 5,000+) and one snapshot with no daily timestamps.
- The discovery-call MP3 was not transcribed.
