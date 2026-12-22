"""Check numerical scoring with negative, flat, pending and legacy outcomes."""
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from reports import _movement_scores, movement_review, records


def estimates():
    return pd.DataFrame({
        "expected_move": [.02, .02, .02, .03, None],
        "forward_return": [-.03, .01, .00, None, -.80],
        "return_p10": [-.03, -.01, .005, -.01, None],
        "return_p90": [.01, .01, .02, .03, None],
        "uncertainty": ["High", "Lower", "Moderate", "High", None],
        "call": ["Abstain", "Higher", "Abstain", "Abstain", "Lower"],
    }, index=pd.date_range("2025-01-05", periods=5))


class MovementReviewTests(TestCase):
    def test_bounds_include_equality_and_keep_sign(self):
        rows = estimates()
        before = rows.copy()
        scored = _movement_scores(rows)
        self.assertEqual(scored.in_range.dropna().tolist(), [True, True, False])
        self.assertEqual(scored.actual_move.dropna().tolist(), [.03, .01, .00])
        self.assertAlmostEqual(scored.absolute_move_error.mean(), .04 / 3)
        self.assertEqual(scored.expected_move.count(), 3)
        pd.testing.assert_frame_equal(rows, before)

    @patch("reports.st")
    def test_private_issued_report_excludes_missing_or_pending(self, ui):
        rows = estimates().rename(columns={"forward_return": "realized_return"})
        movement_review(rows, "Saved forecasts")
        text = ui.markdown.call_args.args[0]
        self.assertIn("3 resolved move estimates", text)
        self.assertIn("1.33%", text)
        self.assertIn("2.00%", text)
        self.assertIn("1.33 percentage points", text)
        note = ui.caption.call_args.args[0]
        self.assertIn("66.7%", note)
        self.assertIn("withheld on 1 of 1", note)
        movement_review(rows[["realized_return", "call"]], "Older rows")
        self.assertIn("No resolved move estimates", ui.caption.call_args.args[0])

    @patch("reports.st")
    def test_missing_intervals_or_labels_are_not_scored_as_zero(self, ui):
        rows = estimates().drop(columns=["return_p90", "uncertainty"])
        movement_review(rows)
        self.assertIn("No ranges to score", ui.caption.call_args.args[0])
        self.assertIn("No uncertainty labels", ui.caption.call_args.args[0])

    def test_export_includes_outcomes_for_abstentions(self):
        rows = estimates().iloc[:3].copy()
        rows["outcome_date"] = rows.index + pd.Timedelta(days=1)
        rows["actual"] = [-1, 1, 0]
        rows["forecast_class"] = [-1, 1, 1]
        report = records(rows, "Astra")
        self.assertEqual(report.in_range.tolist(), [True, True, False])
        self.assertAlmostEqual(report.absolute_move_error.mean(), .04 / 3)
        self.assertEqual(report.call_correct.count(), 1)
