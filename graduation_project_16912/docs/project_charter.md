# Project charter - Sprints Learner Progression & Employment Analytics System
**Problem:** learner progression data sits in raw CSV exports; cohort health and top talent for Cairo and Riyadh hiring partners are slow to see.
**Scope:** Python (stdlib) ETL -> SQLite star schema -> SQL insights -> Excel tactical dashboard -> Power BI executive dashboard; report, deck, demo.
**Success criteria:** every functional requirement works on the starter assets; referential integrity (no orphans); documented code; brand-consistent dashboards (navy #0B2A4A, teal #009E8E, Calibri).
**Risks:** dirty/ambiguous values (e.g. '8,5'); tiny sample vs the 5,000+ rows promised; Power BI Desktop availability.
**Assumptions:** ambiguous scores are read on the 0-100 scale; missing components are re-weighted; the export is a single snapshot.
