"""huseyin_association_checks.py - huseyin_association_rules.py icin dogrulama testleri
=====================================================================================
Repoya kalici bir sey yazmaz (cikti klasoru korumasini denerken gecici bir klasor olusturup siler;
split sabitleme testi icin isletim sisteminin gecici klasorunu kullanir). Calistirma:

    python experiments/huseyin_association_checks.py

Kontroller:
  1. Apriori (src/association._apriori_with_target) == kaba kuvvet sayim (sentetik + gercek veri)
  2. support / confidence / lift / Fisher p / BH == bagimsiz hesap (scipy)
  3. MMS esigi ve improvement == bagimsiz hesap
  4. evaluate_rules == mine_rules sayimlari; deneye ozel ayarlar (olcekli improvement, duzeltmesiz p)
     beklenen kural kumesini veriyor
  5. Productive testi == alt populasyonda scipy fisher_exact
  6. Holdout korumasi: sadece development satirlari; fold'lar ve accident_id split v2 dosyasiyla ayni
  7. Kaza gruplari ve fold'lar: gruplar split'in accident_id'si, bir kazanin satirlari ayni kaza
     anahtarini tasiyor, hicbir kaza iki kaza bazli fold'a yayilmiyor, katmanlama tutuyor;
     satir bazli kiyas fold'lari deterministik ve gercekten kazalari boluyor
  8. Fold icinde ayri onisleme (kesif kismina fit) AYNI kurallari ve AYNI held-out sayimlarini veriyor
     (kaza bazli ve satir bazli fold'lar)
  9. Azra'nin agac kurallari dogru ayristiriliyor (yapraklar satirlari bolusturuyor; agac bu split'te
     egitildiyse yaprak n ve Serious orani dosyayla ayni, degilse karsilastirma atlaniyor)
 10. Run adi, cikti klasoru korumasi (once dogrula sonra sil), split sabitleme (satir sonundan
     bagimsiz), bos durumlar
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import traceback
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import false_discovery_control, fisher_exact  # noqa: E402

import config as C  # noqa: E402
import experiments.accident_split_v2 as split_v2  # noqa: E402
import experiments.ece_evaluation as ece  # noqa: E402
import experiments.huseyin_association_rules as H  # noqa: E402
from src.association import _apriori_with_target, build_items, filter_rules, mine_rules  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.utils import bh_adjust, select_features  # noqa: E402

_CACHE: dict = {}


def dev():
    """Development verisi, kaza gruplari ve fold'lar (bir kez hesaplanir)."""
    if "dev" not in _CACHE:
        raw_dev, dev_ids, outer, groups, info = H.load_development()
        data = H.prepare_data(raw_dev)
        assoc = H.association_settings()
        feats = select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
        gfolds = outer   # run() ile ayni: birincil fold'lar split v2'nin outer fold'lari
        rfolds = H.row_level_folds(data.df["severity_original"].astype(str).to_numpy(), len(info["outer_folds"]),
                                   C.RANDOM_STATE)
        _CACHE["dev"] = dict(raw_dev=raw_dev, dev_ids=dev_ids, outer=outer, info=info, data=data, assoc=assoc,
                             feats=feats, groups=groups, gfolds=gfolds, rfolds=rfolds)
    return _CACHE["dev"]


def brute_force(B, target, min_count, max_len, item_feature):
    TB = B[target]
    out = {}
    for k in range(1, max_len + 1):
        for X in combinations(range(B.shape[1]), k):
            if len({item_feature[i] for i in X}) < k:
                continue
            c = int(np.logical_and.reduce(TB[:, X], axis=1).sum())
            if c >= min_count:
                out[X] = c
    return out


# -----------------------------------------------------------------------------
def check_apriori_bruteforce():
    rng = np.random.default_rng(0)
    n = 600
    syn = pd.DataFrame({f"F{j}": rng.integers(0, 2 + j % 4, n).astype(str) for j in range(6)})
    logit = -1.5 + 1.2 * (syn["F0"] == "1") + 0.8 * (syn["F3"] == "2")
    t_syn = rng.random(n) < 1 / (1 + np.exp(-logit.to_numpy()))
    d = dev()
    real = d["data"].df.iloc[:2500]
    t_real = (real["target"] == "Serious").to_numpy()
    cases = [(syn, list(syn.columns), t_syn, mc, ml) for mc in (5, 15, 40) for ml in (1, 2, 3)]
    cases += [(real, d["feats"][:8], t_real, mc, 3) for mc in (10, 25)]
    total = 0
    for df, fs, t, min_count, max_len in cases:
        B, names = build_items(df, fs, ("Missing", "Rare"))
        item_feature = [nm.split("=", 1)[0] for nm in names]
        got = _apriori_with_target(B, t, min_count, max_len, item_feature)
        exp = brute_force(B, t, min_count, max_len, item_feature)
        assert exp, "brute force found nothing: the case would pass vacuously"
        assert got == exp, f"Apriori != brute force (min_count={min_count}, max_len={max_len}): {len(got)} vs {len(exp)}"
        total += len(exp)
    return f"{len(cases)} cases, {total:,} frequent itemsets, identical"


def check_metrics_against_scipy():
    d = dev()
    data, assoc = d["data"], d["assoc"]
    mined = H.mine_targets(data.df, d["feats"], assoc)
    n_checked = 0
    for col, value in assoc["targets"]:
        cand = mined[H.target_name(col, value)]["candidates"]
        assert len(cand) > 100
        tvec = (data.df[col] == value).to_numpy()
        N, nT = len(tvec), int(tvec.sum())
        for r in cand.sample(150, random_state=1).itertuples(index=False):
            a, b = r.count_XT, r.count_X - r.count_XT
            c, dd = nT - r.count_XT, N - nT - (r.count_X - r.count_XT)
            p = fisher_exact([[a, b], [c, dd]], alternative="greater").pvalue
            assert np.isclose(r.p_value, p, rtol=1e-6, atol=1e-12), (r.antecedent, r.p_value, p)
            assert np.isclose(r.support, a / N) and np.isclose(r.confidence, a / r.count_X)
            assert np.isclose(r.lift, (a / r.count_X) / (nT / N))
            n_checked += 1
        assert np.allclose(bh_adjust(cand["p_value"].to_numpy()),
                           false_discovery_control(cand["p_value"].to_numpy(), method="bh"), atol=1e-12)
    return f"{n_checked} rules: Fisher/support/confidence/lift match scipy; BH matches false_discovery_control"


def check_mms_and_improvement():
    d = dev()
    df, assoc = d["data"].df, d["assoc"]
    B, names = build_items(df, d["feats"], ("Missing", "Rare"))
    sup = B.mean(axis=0)
    n_checked = 0
    for col, value in assoc["targets"]:
        tname = H.target_name(col, value)
        tvec = (df[col] == value).to_numpy()
        cand, _ = mine_rules(B, names, tvec, tname, assoc)
        p_t = tvec.mean()
        mis = np.maximum(assoc["mis_beta"] * sup, assoc["mis_floor"])
        for i, nm in enumerate(names):
            if nm in (assoc.get("mis_overrides") or {}):
                mis[i] = assoc["mis_overrides"][nm]
        mis_t = (assoc.get("mis_overrides") or {}).get(tname, max(assoc["mis_beta"] * p_t, assoc["mis_floor"]))
        for r in cand.sample(200, random_state=2).itertuples(index=False):
            X = r.items
            assert np.isclose(r.mis_threshold, min(mis[list(X)].min(), mis_t)), r.antecedent
            assert r.passes_support == (r.support >= r.mis_threshold - 1e-12)
            subs = [p_t]
            for k in range(1, len(X)):
                for s in combinations(X, k):
                    m = np.logical_and.reduce(B[:, s], axis=1)
                    subs.append((m & tvec).sum() / m.sum())
            assert np.isclose(r.improvement, r.confidence - max(subs), atol=1e-12), r.antecedent
            n_checked += 1
    return f"{n_checked} rules: MIS threshold, passes_support and improvement recomputed independently"


def check_evaluator_and_experiment_settings():
    d = dev()
    data, feats = d["data"], d["feats"]
    mined = H.mine_targets(data.df, feats, d["assoc"])
    for col, value in d["assoc"]["targets"]:
        cand = mined[H.target_name(col, value)]["candidates"]
        tvec = (data.df[col] == value).to_numpy()
        ev = H.evaluate_rules(data.df, cand["item_pairs"], tvec)
        assert np.array_equal(ev["count_X"].to_numpy(), cand["count_X"].to_numpy())
        assert np.array_equal(ev["count_XT"].to_numpy(), cand["count_XT"].to_numpy())
        assert np.allclose(ev["p_value"].to_numpy(), cand["p_value"].to_numpy(), rtol=1e-9, atol=1e-15)
        assert np.allclose(ev["lift"].to_numpy(), cand["lift"].to_numpy())

    def keys(rules):
        return set(rules["rule_key"]) if len(rules) else set()
    # (a) olcekli improvement: beklenen kume src filter_rules ile bagimsiz olarak
    a2 = H.association_settings({"min_improvement_lift": 0.13})
    m2 = H.mine_targets(data.df, feats, a2)
    for col, value in a2["targets"]:
        t = H.target_name(col, value)
        p_t = (data.df[col] == value).mean()
        expected = filter_rules(m2[t]["candidates"], {**a2, "min_improvement": 0.13 * p_t})
        assert keys(m2[t]["rules"]) == keys(expected), t
    fat = H.target_name(*a2["targets"][1])
    assert (m2[fat]["rules"]["improvement"] < 0.02).any(), "scaling had no effect on Fatal"
    # (b) duzeltmesiz anlamlilik: p_value < alpha ile filtre
    a3 = H.association_settings({"significance": "raw"})
    m3 = H.mine_targets(data.df, feats, a3)
    for col, value in a3["targets"]:
        t = H.target_name(col, value)
        c = m3[t]["candidates"].copy()
        c["significant"] = c["p_value"] < a3["alpha"]
        assert keys(m3[t]["rules"]) == keys(filter_rules(c, a3)), t
    # (c) bos sozluk override'i gercekten temizliyor
    assert H.association_settings({"mis_overrides": {}})["mis_overrides"] == {}
    assert H.association_settings()["mis_overrides"] == C.ASSOCIATION["mis_overrides"]
    return ("evaluate_rules reproduces every candidate; scaled improvement and raw-p variants give the "
            f"independently expected rule sets ({len(m2[fat]['rules'])} Fatal rules scaled); empty override clears")


def check_productive():
    d = dev()
    df = d["data"].df
    mined = H.mine_targets(df, d["feats"], H.association_settings({"min_improvement": 0.0}))
    n = 0
    for t, res in mined.items():
        col, value = t.split("=", 1)
        tvec = (df[col] == value).to_numpy()
        rules = res["rules"]
        assert len(rules) > 20
        for r in rules.sample(40, random_state=3).itertuples(index=False):
            ps = []
            for i in range(len(r.item_pairs)):
                rest = r.item_pairs[:i] + r.item_pairs[i + 1:]
                parent = np.ones(len(df), dtype=bool)
                for f, v in rest:
                    parent &= (df[f] == v).to_numpy()
                f, v = r.item_pairs[i]
                has = (df[f] == v).to_numpy()
                a = int((parent & has & tvec).sum()); b = int((parent & has & ~tvec).sum())
                c = int((parent & ~has & tvec).sum()); e = int((parent & ~has & ~tvec).sum())
                ps.append(fisher_exact([[a, b], [c, e]], alternative="greater").pvalue)
            assert np.isclose(r.productive_p_max, max(ps), rtol=1e-6, atol=1e-12), (r.antecedent, r.productive_p_max, ps)
            n += 1
    return f"{n} rules: productive p equals scipy Fisher (X vs X without each condition)"


def check_holdout_protection():
    d = dev()
    raw_dev, dev_ids, outer, info, data = d["raw_dev"], d["dev_ids"], d["outer"], d["info"], d["data"]
    plan = pd.read_csv(H.SPLIT_FILE)
    dev_plan = plan[plan["partition"] == "development"].set_index("row_id")
    hold = set(plan.loc[plan["partition"] == "holdout", "row_id"])
    assert np.array_equal(dev_ids, dev_plan.index.to_numpy()), "development ids differ from the split file"
    assert not (set(dev_ids) & hold), "a holdout row reached the experiment"
    assert len(raw_dev) == len(data.df) == len(outer) == info["n_development"] == len(dev_plan)
    assert info["n_holdout_not_used"] == len(hold) and len(hold) > 0
    assert np.array_equal(outer, dev_plan.loc[dev_ids, "outer_fold"].to_numpy()), "fold vector misaligned"
    assert np.array_equal(data.df["target"].to_numpy(), dev_plan.loc[dev_ids, "target"].to_numpy())
    acc_ids = dev_plan.loc[dev_ids, "accident_id"].to_numpy()
    assert np.array_equal(d["groups"], np.unique(acc_ids, return_inverse=True)[1]), "groups != split accident_id"
    hold_acc = set(plan.loc[plan["partition"] == "holdout", "accident_id"])
    assert not (set(acc_ids) & hold_acc), "an accident is on both sides of the split"
    locked = ece.load_settings()
    raw = load_raw(locked["DATA_PATH"], locked["TARGET_COLUMN"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw.iloc[dev_ids].reset_index(drop=True), raw_dev)
    return (f"{len(dev_ids):,} development rows in split order; folds and targets align with the split file; "
            f"{len(hold):,} holdout rows only typo-cleaned for split validation, then dropped; "
            "groups = split accident_id; no accident on both sides")


def check_accident_groups_and_folds():
    d = dev()
    raw_dev, groups, gfolds, rfolds, data = d["raw_dev"], d["groups"], d["gfolds"], d["rfolds"], d["data"]
    # Ayni gruptaki satirlar kaza anahtarinin tamamini paylasir; gruplar ham sirada artan ve bitisik.
    k = raw_dev[H.ACCIDENT_KEY].fillna("NaN").astype(str)
    assert (k.groupby(groups).nunique() == 1).all().all(), "rows of one accident differ on the accident key"
    assert groups[0] == 0 and np.all(np.diff(groups) >= 0) and np.all(np.diff(groups) <= 1)
    # Ham veride ayni tanimin yeniden hesabi split dosyasiyla ayni (tek kaynak: split_v2.make_accident_id)
    locked = ece.load_settings()
    raw = load_raw(locked["DATA_PATH"], locked["TARGET_COLUMN"]).reset_index(drop=True)
    acc_all = split_v2.make_accident_id(raw)
    assert np.array_equal(np.unique(acc_all[d["dev_ids"]], return_inverse=True)[1], groups)
    per_group = pd.Series(gfolds).groupby(groups).nunique()
    assert (per_group == 1).all(), "an accident group is split across grouped folds"
    y = (data.df["target"] == "Serious").to_numpy()
    nf = len(np.unique(gfolds))
    rates = [y[gfolds == f].mean() for f in range(nf)]
    assert max(abs(r - y.mean()) for r in rates) < 0.01, rates
    again = H.row_level_folds(data.df["severity_original"].astype(str).to_numpy(), nf, C.RANDOM_STATE)
    assert np.array_equal(again, rfolds), "row-level folds are not deterministic"
    st = H.accident_stats(raw_dev, groups, gfolds, rfolds)
    assert st["accidents_spanning_grouped_folds"] == 0
    assert st["accidents_spanning_row_level_folds"] > 0, "row-level comparison folds should split accidents"
    assert st["severity_agreement_same_accident_pairs"] > 0.95
    return (f"{st['n_accident_groups']:,} accidents ({st['rows_per_accident']:.2f} rows each) = split accident_id; "
            f"0 accidents across grouped folds (row-level comparison: {st['accidents_spanning_row_level_folds']:,}); "
            f"fold Serious rates {min(rates):.3f}-{max(rates):.3f}")


def check_fold_preprocessing_invariance():
    """Her fold: onisleme SADECE kesif satirlarina fit edilse de kurallar ve held-out sayimlari ayni."""
    d = dev()
    raw_dev, data, assoc, feats = d["raw_dev"], d["data"], d["assoc"], d["feats"]
    locked = ece.load_settings()
    pairs = 0
    for scheme, folds in (("grouped", d["gfolds"]), ("row-level", d["rfolds"])):
        for k in sorted(np.unique(folds)):
            disc_a = data.df.loc[folds != k].reset_index(drop=True)
            val_a = data.df.loc[folds == k].reset_index(drop=True)
            mined_a = H.mine_targets(disc_a, feats, assoc)
            raw_disc = raw_dev.loc[folds != k].reset_index(drop=True)
            raw_val = raw_dev.loc[folds == k].reset_index(drop=True)
            data_b = H.prepare_data(raw_disc)
            feats_b = select_features(data_b.feature_cols, assoc.get("features"), where="ASSOCIATION")
            mined_b = H.mine_targets(data_b.df, feats_b, assoc)
            val_b = ece.FoldPreprocessor(locked).fit(raw_disc).transform(raw_val).reset_index(drop=True)
            val_b["target"] = val_a["target"].to_numpy()
            val_b["severity_original"] = val_a["severity_original"].to_numpy()
            for col, value in assoc["targets"]:
                t = H.target_name(col, value)
                ra, rb = mined_a[t]["rules"], mined_b[t]["rules"]
                ka = sorted(ra["rule_key"]) if len(ra) else []
                kb = sorted(rb["rule_key"]) if len(rb) else []
                assert ka == kb, f"{scheme} fold {k}, {t}: rule sets differ ({len(ka)} vs {len(kb)})"
                if ka:
                    ma, mb = ra.set_index("rule_key").loc[ka], rb.set_index("rule_key").loc[ka]
                    assert np.array_equal(ma["count_X"], mb["count_X"]) and np.array_equal(ma["count_XT"], mb["count_XT"])
                    tv = (val_a[col] == value).to_numpy()
                    ea = H.evaluate_rules(val_a, ra["item_pairs"], tv)
                    eb = H.evaluate_rules(val_b, ra["item_pairs"], tv)
                    assert ea.equals(eb), f"{scheme} fold {k}, {t}: held-out counts differ"
                pairs += len(ka)
    assert pairs > 50
    return f"grouped + row-level folds x 2 targets: identical rules ({pairs} rule x fold pairs) and held-out counts"


def check_tree_parser():
    import json
    d = dev()
    data = d["data"]
    tree = next(iter(json.loads(H.FINAL_TREE_FILE.read_text(encoding="utf-8"))))
    leaves = pd.read_csv(H.TREE_RULES_DIR / f"rules_{tree}.csv", encoding="utf-8-sig")
    y = (data.df["target"] == "Serious").to_numpy()
    total = sum(H.condition_mask(data.df, H.parse_tree_rule(r, data.df)).astype(int) for r in leaves["rule"])
    assert (total == 1).all(), "leaves do not partition the development rows"
    assert H._parse_value_set("{a, b, c}", {"a, b", "c", "d"}) == {"a, b", "c"}
    fitted_here = True
    for leaf in leaves.itertuples(index=False):
        m = H.condition_mask(data.df, H.parse_tree_rule(leaf.rule, data.df))
        fitted_here &= bool(m.sum() == leaf.support_n and abs(y[m].mean() - leaf.Serious_rate) < 5e-4)
    if fitted_here:   # tam karsilastirma run() icinde gercek kurallarla yapilir
        return f"{len(leaves)} leaves of {tree}: n and Serious rate match the file; leaves partition all rows"
    # Agac baska satirlarda egitilmis: compare_with_tree kurallara bakmadan atlamali (bos girdi yeterli)
    tc, _, _, reason = H.compare_with_tree(data, {}, d["assoc"], {})
    assert tc is None and reason, "a tree fitted elsewhere must be skipped with a reason"
    # Ayristiricinin kendisi: agacin egitildigi satirlarda (split v1 development) her yaprak n ve Serious orani
    # dosyayla ayni olmali. Sadece ayristirici testi; split v1 hicbir sonuca girmez.
    v1 = ROOT / "outputs" / "ece_shared_split_v1" / "splits.csv"
    if not v1.exists():
        return f"{len(leaves)} leaves of {tree} partition all rows; skipped (fitted elsewhere, v1 split not found)"
    locked = ece.load_settings()
    raw = load_raw(locked["DATA_PATH"], locked["TARGET_COLUMN"]).reset_index(drop=True)
    plan = ece.load_plan(v1, raw, locked)
    df1 = H.prepare_data(raw.iloc[plan.index[plan["partition"] == "development"]].reset_index(drop=True)).df
    y1 = (df1["target"] == "Serious").to_numpy()
    for leaf in leaves.itertuples(index=False):
        m = H.condition_mask(df1, H.parse_tree_rule(leaf.rule, df1))
        assert m.sum() == leaf.support_n, (leaf.rule, m.sum(), leaf.support_n)
        assert abs(y1[m].mean() - leaf.Serious_rate) < 5e-4, leaf.rule
    return (f"{len(leaves)} leaves of {tree}: parser reproduces every leaf n and Serious rate on the rows the tree "
            "was fitted on (split v1 development); leaves partition the v2 rows; on v2 the comparison is skipped "
            "with a reason")


def check_protection_and_edge_cases():
    for bad in ["", "huseyin_", "ece_x", "../huseyin_x", "huseyin_a/b", "baseline"]:
        try:
            H.check_run_name(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad run name {bad!r}")
    assert H.check_run_name("huseyin_association_v2") == "huseyin_association_v2"
    name = "huseyin_check_exists_tmp"
    tmp = Path(C.OUTPUT_DIR) / name
    tmp.mkdir(exist_ok=False)
    marker = tmp / "marker.txt"
    marker.write_text("keep", encoding="utf-8")
    try:
        try:   # overwrite=False -> hic dokunmadan hata
            H.run(name)
            raise AssertionError("run() overwrote an existing run directory")
        except FileExistsError:
            pass
        try:   # overwrite=True ama gecersiz split -> once dogrulama hatasi, eski cikti korunur
            H.run(name, split_file=ROOT / "outputs" / "no_such_split.csv", overwrite=True)
            raise AssertionError("run() accepted a missing split file")
        except FileNotFoundError:
            pass
        assert marker.exists(), "previous outputs were deleted before validation"
    finally:
        shutil.rmtree(tmp)
    with tempfile.TemporaryDirectory() as td:   # baska bir split dosyasi reddedilir
        alt = Path(td) / "splits.csv"
        alt.write_bytes(H.SPLIT_FILE.read_bytes() + b"\n")
        shutil.copy(H.SPLIT_FILE.with_suffix(".json"), alt.with_suffix(".json"))
        try:
            H.load_development(alt)
            raise AssertionError("a different split file was accepted")
        except ValueError:
            pass
        lf = H.SPLIT_FILE.read_bytes().replace(bytes([13, 10]), bytes([10]))   # ayni icerik, CRLF satir sonlari
        alt.write_bytes(lf.replace(bytes([10]), bytes([13, 10])))
        assert H.load_development(alt)[4]["split_sha256_lf"] == H.EXPECTED_SPLIT_SHA256, "CRLF copy rejected"
    empty = H.pooled_by_rule(pd.DataFrame(columns=["fold", "target", "rule_key"]))
    assert list(empty.columns) == H.POOLED_COLS
    return ("bad names rejected; existing output kept unless valid; foreign split rejected; CRLF copy of the "
            "split accepted; empty cross-fit handled")


CHECKS = [check_apriori_bruteforce, check_metrics_against_scipy, check_mms_and_improvement,
          check_evaluator_and_experiment_settings, check_productive, check_holdout_protection,
          check_accident_groups_and_folds, check_fold_preprocessing_invariance, check_tree_parser,
          check_protection_and_edge_cases]


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    failed = 0
    for chk in CHECKS:
        try:
            print(f"PASS  {chk.__name__}: {chk()}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {chk.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)
