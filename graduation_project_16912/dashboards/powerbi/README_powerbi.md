# Power BI executive dashboard - build notes

**Status:** `sprints_executive_dashboard.pbix` is now included (built in Power BI Desktop from `sprints_model_data.xlsx`). The notes below are the original build spec.

_Original note:_ the pbix could not be produced earlier. A .pbix is a binary
package that only Power BI Desktop can write, and Power BI Desktop was not available in the build environment.
Nothing was faked: this folder contains the exact model and measures to rebuild it in ~15 minutes.

## Steps
1. Install the SQLite ODBC driver, create a DSN pointing at `data/sprints_analytics.db`, then
   *Get data > ODBC* and load the 5 tables (`dim_cohort`, `dim_date`, `dim_assignment_type`, `dim_learner`, `fact_learner_performance`).
2. Model view: relationships are 1 -> * from every `dim_*` key to the matching key in `fact_learner_performance`
   (`cohort_key`, `date_key`, `type_key`, `learner_key`), single direction.
3. Paste everything in `measures.dax` (3 calculated columns using row context, 6 measures).
4. Pages (brand: navy #0B2A4A, teal #009E8E, grey #555555, Calibri):
   - **1 MENA overview** - cards (Learners, Avg Readiness, Placement Rate, At Risk Learners), map/column by `Market`/`city`, drill hierarchy Market > city > cohort_id > learner_id.
   - **2 Cohort health** - clustered bars of average score by cohort and assessment type, attendance vs readiness scatter.
   - **3 Learner profile** - drill-through page filtered by `learner_id` (table with score, attendance, engagement, match status).
5. Enable *drill down* on the hierarchy visuals (Market > City > Cohort > Learner) and *drill-through* from page 1 to page 3.
