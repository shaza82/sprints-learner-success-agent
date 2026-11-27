"""Unit tests (stdlib unittest) for the Sprints ETL pipeline."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import data_processor as dp


class PipelineTests(unittest.TestCase):
    """Checks cleaning, scoring, retake override and referential integrity."""

    def setUp(self):
        self.p = dp.LMSDataProcessor()

    def test_score_parsing(self):
        self.assertEqual(self.p.parse_score("Eighty")[0], 80.0)
        self.assertEqual(self.p.parse_score("8,5")[0], 85.0)
        self.assertEqual(self.p.parse_score("85%")[0], 85.0)
        self.assertEqual(self.p.parse_score("105")[0], 100.0)
        self.assertIsNone(self.p.parse_score("N/A")[0])

    def test_attendance_and_minutes(self):
        self.assertAlmostEqual(self.p.parse_attendance("95/100"), 0.95)
        self.assertAlmostEqual(self.p.parse_attendance("98%"), 0.98)
        self.assertEqual(self.p.parse_minutes("15 hrs"), 900.0)
        self.assertEqual(self.p.parse_minutes("1.2k mins"), 1200.0)
        self.assertIsNone(self.p.parse_minutes("-150"))

    def test_polymorphism(self):
        self.assertIsNone(dp.DataProcessor().clean_record({}))      # stub
        self.assertIsNone(self.p.clean_record({"learner_id": "", "cohort_id": "x"}))

    def test_retake_override(self):
        a = {"learner_id": "L-1", "assignment_score": 60.0, "quiz_score": 90.0}
        b = {"learner_id": "L-1", "assignment_score": 80.0, "quiz_score": 70.0}
        out = dp.keep_best_attempt([a, b])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]["assignment_score"], out[0]["quiz_score"]), (80.0, 90.0))

    def test_score_is_float_and_groups(self):
        rec = {"assignment_score": 80.0, "quiz_score": 90.0, "attendance_rate": 0.9, "engagement_minutes": 1500.0}
        self.assertIsInstance(dp.readiness_score(rec), float)
        self.assertAlmostEqual(dp.readiness_score(rec), 0.4*80 + 0.3*90 + 0.2*90 + 0.1*100)
        self.assertEqual(dp.study_group("L-1004"), 1)

    def test_full_run_has_no_orphans(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        _, _, violations = dp.run(os.path.join(root, "data", "sprints_raw_learner_logs.csv"),
                                  os.path.join(root, "data", "sprints_analytics.db"))
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
