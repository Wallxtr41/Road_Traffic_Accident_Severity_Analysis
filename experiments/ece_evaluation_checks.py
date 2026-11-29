"""Small synthetic checks: python experiments/ece_evaluation_checks.py.

Checks run in a temporary folder and never evaluate the real-data holdout.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ece_evaluation as E


def synthetic():
    n = 120
    return pd.DataFrame({
        "Time": ["11:10:00"] * n,
        "Day_of_week": ["Monday", "Tuesday"] * (n // 2),
        "Age_band_of_driver": ["18-30"] * n,
        "Weather_conditions": ["Normal"] * 100 + ["Raining"] * 20,
        "Number_of_vehicles_involved": [1, 2, 3] * (n // 3),
        "Number_of_casualties": [1] * n,
        "Service_year_of_vehicle": [np.nan] * n,
        "Accident_severity": ["Serious Injury" if i % 5 == 0 else "Slight Injury" for i in range(n)],
    })


class EvaluationChecks(unittest.TestCase):
    def setUp(self):
        self.settings = E.load_settings()
        self.raw = synthetic()

    def test_locked_settings_and_config_not_mutated(self):
        before = copy.deepcopy(E.C.PREPROCESSING)
        with self.assertRaises(ValueError):
            E.load_settings({"PREPROCESSING": {"missing_strategy": "mode"}})
        E.load_settings({"CLASSIFICATION": {"decision_threshold": 0.4}})
        self.assertEqual(before, E.C.PREPROCESSING)

    def test_split_is_reproducible_disjoint_and_complete(self):
        a = E.make_plan(self.raw, self.settings, inner_folds=3, outer_folds=3)
        b = E.make_plan(self.raw, self.settings, inner_folds=3, outer_folds=3)
        pd.testing.assert_frame_equal(a, b)
        dev = set(a.loc[a.partition == "development", "row_id"])
        test = set(a.loc[a.partition == "holdout", "row_id"])
        self.assertFalse(dev & test)
        self.assertEqual(dev | test, set(range(len(self.raw))))
        self.assertTrue((a.loc[a.partition == "holdout", "inner_fold"] == -1).all())

    def test_preprocessing_training_only_and_unseen_values(self):
        train = self.raw.iloc[:60].copy()
        train.loc[0:3, "Weather_conditions"] = "RareInTrain"
        prep = E.FoldPreprocessor(self.settings).fit(train)
        state = copy.deepcopy(prep.state())
        held = self.raw.iloc[60:].copy()
        held["Weather_conditions"] = "RareInTrain"
        held["Service_year_of_vehicle"] = "Above 10yr"
        result = prep.transform(held)
        self.assertNotIn("Number_of_casualties", result)
        self.assertNotIn("Service_year_of_vehicle", result)
        self.assertEqual(set(result.Weather_conditions), {"Rare"})
        held.loc[held.index[0], "Weather_conditions"] = "Unknown"
        held.loc[held.index[1], "Weather_conditions"] = "NewCategory"
        result = prep.transform(held)
        self.assertEqual(result.iloc[0].Weather_conditions, "Missing")
        self.assertEqual(result.iloc[1].Weather_conditions, "NewCategory")
        self.assertEqual(prep.state(), state)

    def test_metrics_and_positive_probability_column(self):
        y = np.array(["Slight", "Slight", "Serious", "Serious"])
        proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])
        m = E.metrics(y, proba, self.settings)
        self.assertAlmostEqual(m["recall_Serious"], 1.0)
        self.assertAlmostEqual(m["precision_Serious"], 2 / 3)
        self.assertAlmostEqual(m["f1_Serious"], 0.8)
        self.assertAlmostEqual(m["roc_auc"], 1.0)

    def test_selection_metric_ranking_default_override_ties_and_invalid(self):
        summary = pd.DataFrame({
            "candidate": ["stump", "pruned_b", "pruned_a"],
            "macro_f1_mean": [0.574, 0.573, 0.531],
            "roc_auc_mean": [0.577, 0.609, 0.609],
            "pr_auc_mean": [0.190, 0.207, 0.222],
        }).set_index("candidate")
        settings = copy.deepcopy(self.settings)
        settings["CLASSIFICATION"].pop("selection_metric", None)
        self.assertEqual(E.selection_key(settings), "roc_auc_mean")
        self.assertEqual(E.rank_candidates(summary, settings).candidate.tolist(),
                         ["pruned_a", "pruned_b", "stump"])
        settings["CLASSIFICATION"]["selection_metric"] = "pr_auc"
        self.assertEqual(E.rank_candidates(summary, settings).iloc[0].candidate, "pruned_a")
        settings["CLASSIFICATION"]["selection_metric"] = "macro_f1"
        self.assertEqual(E.rank_candidates(summary, settings).iloc[0].candidate, "stump")
        settings["CLASSIFICATION"]["selection_metric"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unknown selection_metric"):
            E.rank_candidates(summary, settings)

    def test_all_modes_on_synthetic_data_and_no_holdout_in_cv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_path = root / "raw.csv"
            self.raw.to_csv(data_path, index=False)
            settings = copy.deepcopy(self.settings)
            settings.update(DATA_PATH=data_path, OUTPUT_DIR=root / "outputs")
            specs = {"small_tree": {"algorithm": "cart", "max_depth": 2, "min_samples_leaf": 2},
                     "small_entropy": {"algorithm": "cart", "criterion": "entropy", "max_depth": 2}}
            real_fit = E.FoldPreprocessor.fit
            with patch.object(E, "load_settings", return_value=settings):
                split = E.run("ece_synthetic_split", inner_folds=2, outer_folds=2)
                plan = pd.read_csv(split / "splits.csv")
                # Marker cannot influence model selection or preprocessing.
                marked = self.raw.copy()
                marked.loc[plan.partition == "holdout", "Weather_conditions"] = "HOLDOUT_SENTINEL"
                marked.to_csv(data_path, index=False)
                E.write_json(split / "splits.json", E.plan_metadata(marked, settings, plan))

                def checked_fit(obj, rows):
                    self.assertNotIn("HOLDOUT_SENTINEL", rows.Weather_conditions.to_list())
                    return real_fit(obj, rows)

                with patch.object(E.FoldPreprocessor, "fit", checked_fit):
                    cv = E.run("ece_synthetic_cv", mode="cv", split_file=split / "splits.csv", candidate_specs=specs)
                    nested = E.run("ece_synthetic_nested", mode="nested", split_file=split / "splits.csv", candidate_specs=specs)
                for output in [cv]:
                    config = json.loads((output / "evaluation_config.json").read_text())
                    selected = json.loads((output / "selected_candidate.json").read_text())
                    self.assertEqual(config["selection_metric"], E.selection_key(settings))
                    self.assertEqual(selected["selection_metric"], E.selection_key(settings))
                    table = pd.read_csv(output / "development_cv_summary.csv")
                    self.assertEqual(selected["candidate"], table.iloc[0].candidate)
                    self.assertAlmostEqual(selected["cv_score"], table.iloc[0][E.selection_key(settings)])
                self.assertFalse((cv / "holdout").exists())
                self.assertFalse((nested / "holdout").exists())
                final = E.run("ece_synthetic_final", mode="final", split_file=split / "splits.csv", candidate_specs=specs)
                predictions = pd.read_csv(final / "holdout" / "predictions.csv")
                self.assertEqual(set(predictions.row_id), set(plan.loc[plan.partition == "holdout", "row_id"]))
                with self.assertRaises(FileExistsError):
                    E.run("ece_synthetic_final", mode="prepare")
                with self.assertRaises(ValueError):
                    E.run("baseline", mode="prepare")
                # Fingerprints detect a changed or reordered raw file.
                marked.iloc[::-1].to_csv(data_path, index=False)
                with self.assertRaises(ValueError):
                    E.load_plan(split / "splits.csv", marked.iloc[::-1].reset_index(drop=True), settings)


if __name__ == "__main__":
    unittest.main(verbosity=2)
