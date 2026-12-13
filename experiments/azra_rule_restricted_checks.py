"""Checks for azra_rule_restricted_tree.py and the C4.5 path constraint.
python experiments/azra_rule_restricted_checks.py   (the last check runs 2 real folds with a tiny grid, ~1-2 min)
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import azra_rule_restricted_tree as A
from src.trees import C45Model


def synthetic(n=3000, seed=0):
    """c is the strongest predictor, a and b are weaker, d is noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({k: rng.choice(["x", "y", "z"], n) for k in "abcd"})
    logit = -2 + 2.5 * (X.c == "x") + 1.0 * (X.a == "x") + 0.8 * (X.b == "y")
    y = pd.Series(np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Serious", "Slight"))
    return X, y


def tree_paths(node, features, path=()):
    """All root-to-node feature sequences of a fitted C45Model."""
    if node["children"] is None:
        yield path
        return
    f = features[node["feature"]]
    for child in node["children"].values():
        yield from tree_paths(child, features, path + (f,))


def toy_rules(keys):
    pairs = [tuple(tuple(i.split("=", 1)) for i in k.split(" AND ")) for k in keys]
    return pd.DataFrame({"rule_key": keys, "item_pairs": pairs, "n_conditions": [len(p) for p in pairs],
                         "count_X": 50, "lift": 1.5})


class C45Constraint(unittest.TestCase):
    def setUp(self):
        self.X, self.y = synthetic()
        self.kw = dict(max_depth=None, min_samples_leaf=20, min_gain_ratio=0.0, class_weight="balanced")

    def test_no_constraint_is_unchanged(self):
        base = C45Model(**self.kw).fit(self.X, self.y)
        none = C45Model(**self.kw, allowed_roots=None, feature_graph=None).fit(self.X, self.y)
        full = C45Model(**self.kw, allowed_roots=list("abcd"),
                        feature_graph={f: set("abcd") - {f} for f in "abcd"}).fit(self.X, self.y)
        np.testing.assert_array_equal(base.predict_proba(self.X), none.predict_proba(self.X))
        np.testing.assert_array_equal(base.predict_proba(self.X), full.predict_proba(self.X))

    def test_unconstrained_tree_uses_c_first(self):
        m = C45Model(**self.kw).fit(self.X, self.y)
        self.assertEqual(m.features[m.root["feature"]], "c")

    def test_roots_and_path_graph_are_respected(self):
        graph = {"a": {"b"}, "b": {"a"}}
        m = C45Model(**self.kw, allowed_roots=["a"], feature_graph=graph).fit(self.X, self.y)
        self.assertEqual(m.features[m.root["feature"]], "a")
        for path in tree_paths(m.root, m.features):
            self.assertTrue(set(path) <= {"a", "b"}, path)
            for i in range(1, len(path)):          # each split is a neighbour of something earlier on the path
                self.assertTrue(any(path[i] in graph.get(p, ()) for p in path[:i]), path)

    def test_isolated_root_gives_single_split_level(self):
        m = C45Model(**self.kw, allowed_roots=["c"], feature_graph={"c": set()}).fit(self.X, self.y)
        self.assertTrue(all(len(p) <= 1 for p in tree_paths(m.root, m.features)))


class RuleHelpers(unittest.TestCase):
    def test_fields_and_graph(self):
        r = toy_rules(["V=1", "V=1 AND L=dark", "V=1 AND T=night AND S=wet"])
        self.assertEqual(A.rule_fields(r), ["L", "S", "T", "V"])
        g = A.cooccurrence_graph(r)
        self.assertEqual(g["V"], {"L", "T", "S"})
        self.assertEqual(g["L"], {"V"})
        self.assertEqual(g["T"], {"V", "S"})

    def test_rule_columns(self):
        X = pd.DataFrame({"V": ["1", "2", "1"], "L": ["dark", "dark", "day"]})
        cols = A.rule_columns(X, toy_rules(["V=1 AND L=dark", "L=dark"]))
        self.assertEqual(cols.RULE_01.tolist(), ["1", "0", "0"])
        self.assertEqual(cols.RULE_02.tolist(), ["1", "1", "0"])

    def test_random_fields(self):
        f = list("abcdefghij")
        d1, d2 = A.random_fields(f, 4, 3, 7), A.random_fields(f, 4, 3, 7)
        self.assertEqual(d1, d2)                          # reproducible
        self.assertTrue(all(len(d) == 4 and len(set(d)) == 4 for d in d1))
        self.assertGreater(len({tuple(d) for d in d1}), 1)  # draws differ

    def test_replication_filter(self):
        tr = pd.DataFrame({"accident_id": np.repeat(np.arange(50), 2), "target": ["Serious", "Slight"] * 50})
        raw = pd.DataFrame(index=range(100))
        calls = iter([toy_rules(["A=1", "B=1", "C=1"]),          # full training data
                      toy_rules(["A=1", "B=1"]), toy_rules(["A=1", "B=1"]), toy_rules(["A=1", "B=1"]),
                      toy_rules(["A=1", "C=1"]), toy_rules(["A=1", "B=1"])])   # A: 5/5, B: 4/5, C: 1/5
        with patch.object(A, "mine", side_effect=lambda *a, **k: next(calls)):
            r = A.replicated_rules(raw, tr, {}, {}, n_splits=5, min_count=4).set_index("rule_key")
        self.assertEqual(r.replication.to_dict(), {"A=1": 5, "B=1": 4, "C=1": 1})
        self.assertEqual(r.kept.to_dict(), {"A=1": True, "B=1": True, "C=1": False})

    def test_one_se(self):
        s = pd.DataFrame({"m_mean": [0.610, 0.612, 0.600], "m_std": [0.02, 0.02, 0.02],
                          "n_leaves_mean": [10, 50, 3]}, index=["a", "b", "c"])
        best, pick, thr = A.one_se(s, "m", 10)
        self.assertEqual(best, "b")
        self.assertEqual(pick, "a")                       # c is below 0.612 - 0.0063
        self.assertAlmostEqual(thr, 0.612 - 0.02 / np.sqrt(10))


class RealDataFold(unittest.TestCase):
    """Real split v2, fold 0, tiny grid; rule mining is replaced by a recorder so no validation row reaches it."""

    @classmethod
    def setUpClass(cls):
        cls.settings = A.E.load_settings()
        cls.raw, cls.dev = A.T.load_development(cls.settings)
        cls.grids = {"cart": A.cart_grid([0.001]), "c45": A.c45_grid([0.1])}

    def test_mining_sees_training_rows_only(self):
        seen = []
        original = A.mine

        def recorder(raw_rows, acc_ids, settings, assoc):
            seen.append(set(raw_rows.index))
            return original(raw_rows, acc_ids, settings, assoc)

        assoc = A.H.association_settings({"targets": [("target", "Serious")]})
        with patch.object(A, "mine", side_effect=recorder):
            scores, rules, structure, info = A.run_fold(self.raw, self.dev, 0, self.settings, assoc, self.grids,
                                                        n_splits=3, min_count=2, n_random=2)
        val_rows = set(self.dev[self.dev.inner_fold == 0].row_id)
        self.assertEqual(len(seen), 1 + 3)
        self.assertTrue(all(not (s & val_rows) for s in seen))
        self.assertEqual(set(scores.arm), set(A.ARMS))
        kept = rules[rules.kept]
        if len(kept):   # F = fields of the replicated rules
            self.assertEqual(info["F"], A.rule_fields(kept.assign(item_pairs=kept.item_pairs.map(eval))))
        # restricted CART only sees F; c45_path only uses fields from F
        r = structure[(structure.arm == "c45_path")].used_fields.iloc[0].split(";")
        self.assertTrue(set(r) - {""} <= set(info["F"]))
        self.assertTrue(scores.row_roc_auc.between(0.5, 0.75).all(), scores.row_roc_auc.tolist())

    def test_end_to_end_two_folds(self):
        tmp = Path(tempfile.mkdtemp())
        name = "azra_rule_restricted_selftest"
        try:
            res = A.main(name, folds=[0, 1], repl_splits=3, repl_min=2, n_random=2, grids=self.grids,
                         overwrite=True, results_dir=tmp)
            self.assertEqual(set(res["selected"]), set(A.ARMS))
            self.assertTrue((tmp / f"{name}.md").exists())
            self.assertFalse(res["pairs"].empty)
        finally:
            shutil.rmtree(A.ROOT / "outputs" / name, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
