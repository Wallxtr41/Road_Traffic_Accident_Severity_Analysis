"""huseyin_association_insights.py - Kaza duzeyinde 'ilginc' birliktelikler (kesif amacli, SADECE development)
===========================================================================================================
Birim = kaza (split v2'nin accident_id'si). Kaza X'i icerir <=> kazanin en az bir satiri X'in butun kosullarini
tasir (huseyin_association_rules.py --unit accident ile ayni tanim). Kaza Serious / Fatal <=> en az bir satiri oyle.
Holdout hic kullanilmaz (huseyin_association_rules.load_development).

Bolumler (hepsi outputs/<run-name>/ altina CSV + insights.json + grafik):
  A. Sistematik alt grup taramasi (iki yon): 1-3 kosullu, >= 30 kazali butun kombinasyonlar; tek yonlu Fisher
     (risk: Serious orani yuksek, koruyucu: dusuk) + BH; 'productive' (her kosul katkili). Secime duyarli tekrar:
     her outer fold k icin secim SADECE diger 4 fold'da yapilir, fold k'da olculur.
  B. Isik x arac sayisi: karanlik sadece tek aracli kazalarda mi riskli? (Woolf etkilesim testi, saate gore
     Mantel-Haenszel, fold'lar arasi tutarlilik)
  C. Tek / cok aracli kazalarda baglam kosullari (gun, saat, isik, hava, yol yuzeyi)
  D. Siddet basamagi: P(Serious | X) ve P(Fatal | Serious, X) ayri ayri
  E. Kamyon turleri ve 18 yas alti surucu: arac sayisina gore katmanli (MH) etkiler
  F. Kaza duzeyi baglam ciftlerinde etkilesim taramasi (BH) - 'gizli sinerji' var mi?
  G. Veri tutarliligi: kaza icinde degisen 'kaza duzeyi' sutunlar, mantiken bagli sutunlarin bagimsizligi
  H. Satir mi kaza mi: arac sayisina gore kaza basina satir ve Serious orani (iki sayimda); satir sayimiyla ve kaza
     sayimiyla secilen cross-fit kurallarinin ayni held-out fold'da iki birimde de olculmesi (iki kosunun
     crossfit_rules.csv'sini okur: once huseyin_association_rules.py --unit row ve --unit accident calismali)

ONEMLI: Bu bolumdeki hipotezlerin bir kismi (B-E) development verisinin kesfinden sonra yazildi. Fold'lar arasi
tutarlilik bu yuzden bagimsiz bir dogrulama DEGIL, bir istikrar kontroludur. Bagimsiz dogrulama ancak holdout'ta,
butun kararlar donduruldukten sonra bir kez yapilabilir. Secime duyarli tekrar sadece A ve F'de vardir.

Calistirma (proje klasorunden):
    python experiments/huseyin_association_insights.py            # run: huseyin_association_v2_insights
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, chi2_contingency, fisher_exact, hypergeom, norm  # noqa: E402

import config as C  # noqa: E402
import experiments.huseyin_association_rules as H  # noqa: E402
from src.association import build_items  # noqa: E402
from src.utils import COLORS, bh_adjust, save_fig, set_plot_style  # noqa: E402

DEFAULT_RUN = "huseyin_association_v2_insights"
MIN_ACC = 30            # bir alt grubun en az kaza sayisi (config.ASSOCIATION min_antecedent_count ile ayni)
MAX_LEN = 3
RISK_LIFT, PROT_LIFT, ALPHA = 1.5, 0.6, 0.05
SER = "Serious"
NV1 = "Number_of_vehicles_involved=1"
DARK_LIT, DARK_NL, DARK_UNLIT, DAYLIGHT = ("Light_conditions=Darkness - lights lit",
                                          "Light_conditions=Darkness - no lighting",
                                          "Light_conditions=Darkness - lights unlit", "Light_conditions=Daylight")
# Kaza anahtarinin parcasi olan (bir kazada sabit) ozellikler
ACCIDENT_LEVEL_FEATURES = ["Day_of_week", "Time_period", "Light_conditions", "Weather_conditions",
                           "Road_surface_conditions", "Number_of_vehicles_involved"]
CONTEXT_FEATURES = ["Day_of_week", "Time_period", "Light_conditions", "Weather_conditions", "Road_surface_conditions"]
LORRIES = ["Type_of_vehicle=Lorry (11?40Q)", "Type_of_vehicle=Lorry (41?100Q)", "Type_of_vehicle=Long lorry"]
NV_FEATURE = "Number_of_vehicles_involved"


# -----------------------------------------------------------------------------
# Veri: kaza duzeyi
# -----------------------------------------------------------------------------
class AccData:
    def __init__(self):
        raw_dev, dev_ids, outer, groups, info = H.load_development()
        self.info = info
        data = H.prepare_data(raw_dev)
        self.df = data.df
        self.feats = H.select_features(data.feature_cols, H.association_settings().get("features"), where="ASSOCIATION")
        self.B, self.names = build_items(self.df, self.feats, H.EXCLUDED_ITEM_VALUES)
        self.col = {nm: j for j, nm in enumerate(self.names)}
        self.item_feature = [nm.split("=", 1)[0] for nm in self.names]
        self.groups = H.check_units(groups, len(self.df))
        self.starts = H.unit_starts(self.groups)
        self.G = len(self.starts)
        self.sizes = np.diff(np.r_[self.starts, len(self.groups)])
        self.A = H.unit_any(self.B, self.starts)                      # kaza x item
        sev = self.df["severity_original"].astype(str).to_numpy()
        self.serious = H.unit_any((self.df["target"].astype(str) == SER).to_numpy(), self.starts)
        self.fatal = H.unit_any(sev == "Fatal injury", self.starts)
        outer = np.asarray(outer)
        self.fold = outer[self.starts]
        if not all((outer[s:s + n] == f).all() for s, n, f in zip(self.starts, self.sizes, self.fold)):
            raise ValueError("An accident spans two outer folds.")
        self.folds = sorted(np.unique(self.fold).tolist())
        self.nv = self.df[NV_FEATURE].astype(str).to_numpy()[self.starts]   # kaza duzeyinde sabit

    def has(self, items) -> np.ndarray:
        """Kaza maskesi: en az bir satiri itemset'in butun kosullarini tasiyan kazalar."""
        items = [items] if isinstance(items, str) else list(items)
        if not items:
            return np.ones(self.G, dtype=bool)
        return H.unit_any(np.logical_and.reduce(self.B[:, [self.col[i] for i in items]], axis=1), self.starts)


# -----------------------------------------------------------------------------
# Istatistik yardimcilari (scipy)
# -----------------------------------------------------------------------------
def or_wald(a, b, c, d):
    """Odds ratio, log-OR standart hatasi (hucrede 0 varsa hepsine 0.5 eklenir)."""
    a, b, c, d = (float(x) for x in (a, b, c, d))
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    return (a * d) / (b * c), np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)


def table2(x: np.ndarray, y: np.ndarray, within=None):
    """2x2: [[x&y, x&~y], [~x&y, ~x&~y]] (within maskesi icinde)."""
    w = np.ones(len(x), bool) if within is None else within
    return (int((w & x & y).sum()), int((w & x & ~y).sum()), int((w & ~x & y).sum()), int((w & ~x & ~y).sum()))


def fisher2(t, alternative="two-sided") -> float:
    return float(fisher_exact([[t[0], t[1]], [t[2], t[3]]], alternative=alternative).pvalue)


def woolf(t1, t2):
    """Iki 2x2 tablonun OR orani (etkilesim) ve Woolf z testi."""
    o1, s1 = or_wald(*t1)
    o2, s2 = or_wald(*t2)
    z = (np.log(o1) - np.log(o2)) / np.sqrt(s1 ** 2 + s2 ** 2)
    return o1 / o2, float(2 * norm.sf(abs(z)))


def mantel_haenszel(tables):
    """Katmanli 2x2 tablolar -> (MH OR, CMH ki-kare p). Tek elemanli katmanlar atlanir."""
    num = den = sa = se = sv = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        r1, r0, c1, c0 = a + b, c + d, a + c, b + d
        sa += a
        se += r1 * c1 / n
        sv += r1 * r0 * c1 * c0 / (n * n * (n - 1))
    or_mh = num / den if den > 0 else np.nan
    p = float(chi2.sf((sa - se) ** 2 / sv, 1)) if sv > 0 else np.nan
    return or_mh, p


def nv_strata(D: AccData):
    return [D.nv == v for v in sorted(np.unique(D.nv))]


def per_fold(D: AccData, fn):
    """fn(maske) her outer fold'un kazalarinda ayri hesaplanir -> liste."""
    return [fn(D.fold == k) for k in D.folds]


def direction_kept(values, sign) -> int:
    v = np.asarray(values, dtype=float)
    return int(np.sum(np.sign(np.log(v)) == sign)) if sign else 0


# -----------------------------------------------------------------------------
# A. Sistematik alt grup taramasi + secime duyarli tekrar
# -----------------------------------------------------------------------------
def enumerate_subgroups(D: AccData) -> pd.DataFrame:
    """1-3 kosullu (farkli ozellikler), >= MIN_ACC kazali butun itemset'ler; her fold icin kaza ve Serious sayisi.
    Kaza duzeyinde 'ayni satir' anlami Apriori'nin monotonlugunu korur (ust kume <= alt kume)."""
    K = len(D.folds)
    fidx = np.searchsorted(D.folds, D.fold)

    def fold_counts(mask):
        return (np.bincount(fidx[mask], minlength=K), np.bincount(fidx[mask & D.serious], minlength=K))
    rows = {}
    level = {}
    for j in range(len(D.names)):
        m = D.A[:, j]
        if m.sum() >= MIN_ACC:
            level[(j,)] = m
    for X, m in level.items():
        rows[X] = fold_counts(m)
    for k in range(2, MAX_LEN + 1):
        prev = sorted(level)
        prev_set = set(prev)
        nxt = {}
        for ai in range(len(prev)):
            a = prev[ai]
            for bi in range(ai + 1, len(prev)):
                b = prev[bi]
                if a[:-1] != b[:-1]:
                    break
                cand = a + (b[-1],)
                if len({D.item_feature[i] for i in cand}) < len(cand):
                    continue
                if not all(s in prev_set for s in combinations(cand, k - 1)):
                    continue
                m = H.unit_any(np.logical_and.reduce(D.B[:, cand], axis=1), D.starts)
                if m.sum() >= MIN_ACC:
                    nxt[cand] = None
                    rows[cand] = fold_counts(m)
        level = nxt
    keys = list(rows)
    n_f = np.array([rows[X][0] for X in keys])
    s_f = np.array([rows[X][1] for X in keys])
    out = pd.DataFrame({"items": keys, "n_conditions": [len(X) for X in keys]})
    out["itemset"] = out["items"].map(lambda X: " AND ".join(D.names[i] for i in X))
    out["key"] = out["items"].map(lambda X: " AND ".join(sorted(D.names[i] for i in X)))
    for i, k in enumerate(D.folds):
        out[f"n_f{k}"], out[f"s_f{k}"] = n_f[:, i], s_f[:, i]
    return out


def score_subgroups(sg: pd.DataFrame, D: AccData, train_folds) -> pd.DataFrame:
    """Verilen fold'lardaki kazalarda: n, Serious, oran, lift, tek yonlu Fisher (iki yon) + BH, productive p."""
    n = sum(sg[f"n_f{k}"] for k in train_folds).to_numpy()
    s = sum(sg[f"s_f{k}"] for k in train_folds).to_numpy()
    inside = np.isin(D.fold, train_folds)
    N, S = int(inside.sum()), int((inside & D.serious).sum())
    r = pd.DataFrame({"n": n, "s": s}, index=sg.index)
    r["rate"] = np.divide(s, n, out=np.full(len(n), np.nan), where=n > 0)
    r["lift"] = r["rate"] / (S / N)
    ok = n >= MIN_ACC
    r["p_up"] = np.where(ok, hypergeom.sf(s - 1, N, S, n), np.nan)
    r["p_down"] = np.where(ok, hypergeom.cdf(s, N, S, n), np.nan)
    r["q_up"] = np.nan
    r["q_down"] = np.nan
    r.loc[ok, "q_up"] = bh_adjust(r.loc[ok, "p_up"].to_numpy())
    r.loc[ok, "q_down"] = bh_adjust(r.loc[ok, "p_down"].to_numpy())
    r["N"], r["S"] = N, S
    return r


def productive_p(sg: pd.DataFrame, sc: pd.DataFrame, idx, direction: str) -> float:
    """Her kosul icin: X vs X'ten o kosul cikarilmis ust kume P (X'in kazalari P'nin icinde), tek yonlu
    hipergeometrik; en buyuk p. Tek kosullu kuralda P = butun kazalar (kuralin kendi p'si)."""
    X = sg.at[idx, "items"]
    key_index = _key_index(sg)
    nX, sX = sc.at[idx, "n"], sc.at[idx, "s"]
    ps = []
    for i in range(len(X)):
        rest = X[:i] + X[i + 1:]
        if rest:
            j = key_index[rest]
            nP, sP = sc.at[j, "n"], sc.at[j, "s"]
        else:
            nP, sP = sc.at[idx, "N"], sc.at[idx, "S"]
        ps.append(hypergeom.sf(sX - 1, nP, sP, nX) if direction == "up" else hypergeom.cdf(sX, nP, sP, nX))
    return float(max(ps))


_KEY_CACHE: dict = {}


def _key_index(sg: pd.DataFrame) -> dict:
    k = id(sg)
    if k not in _KEY_CACHE:
        _KEY_CACHE[k] = dict(zip(sg["items"], sg.index))
    return _KEY_CACHE[k]


def select(sg: pd.DataFrame, sc: pd.DataFrame, direction: str) -> pd.Index:
    """BH-anlamli, lift esigini gecen ve productive alt gruplar."""
    if direction == "up":
        cand = sc.index[(sc["q_up"] < ALPHA) & (sc["lift"] >= RISK_LIFT)]
    else:
        cand = sc.index[(sc["q_down"] < ALPHA) & (sc["lift"] <= PROT_LIFT)]
    keep = [i for i in cand if productive_p(sg, sc, i, direction) < ALPHA]
    return pd.Index(keep)


def subgroup_discovery(D: AccData):
    t0 = time.time()
    sg = enumerate_subgroups(D)
    full = score_subgroups(sg, D, D.folds)
    res = {"family_size": int(len(sg)), "enumeration_seconds": round(time.time() - t0, 1)}
    tables, rep_rows = {}, []
    for direction, name in (("up", "risk"), ("down", "protective")):
        sel_full = select(sg, full, direction)
        tab = pd.concat([sg.loc[sel_full, ["itemset", "key", "n_conditions"]], full.loc[sel_full]], axis=1)
        tab["inside_single_vehicle"] = sg.loc[sel_full, "items"].map(lambda X: D.col[NV1] in X).to_numpy() \
            if len(sel_full) else []
        tab["productive_p"] = [productive_p(sg, full, i, direction) for i in sel_full]
        # Alt gruptaki kazalarin kaci tek aracli? (kosullarda arac sayisi olmasa bile; Type_of_collision arac
        # sayisini izlemedigi icin 'arac-arac carpismasi' cok aracli demek degil)
        single = D.nv == "1"
        tab["share_single_vehicle"] = [float(single[D.has([D.names[j] for j in sg.at[i, "items"]])].mean())
                                       for i in sel_full]
        # Secime duyarli tekrar: her fold k icin secim diger fold'larda, olcum fold k'da
        selected_in, kept_in = pd.Series(0, index=sel_full), pd.Series(0, index=sel_full)
        confirmed_in = pd.Series(0, index=sel_full)
        all_sel_counts = {}
        for k in D.folds:
            train = [f for f in D.folds if f != k]
            sc_tr = score_subgroups(sg, D, train)
            sel_tr = select(sg, sc_tr, direction)
            vmask = D.fold == k
            Nv, Sv = int(vmask.sum()), int((vmask & D.serious).sum())
            nv_, sv_ = sg.loc[sel_tr, f"n_f{k}"].to_numpy(), sg.loc[sel_tr, f"s_f{k}"].to_numpy()
            lift_v = np.divide(sv_ / np.maximum(nv_, 1), Sv / Nv)
            kept = (lift_v > 1) if direction == "up" else (lift_v < 1)
            rep_rows.append({"direction": name, "held_out_fold": k, "selected_on_training": int(len(sel_tr)),
                             "held_out_direction_kept": int(kept.sum()),
                             "share_kept": float(kept.mean()) if len(sel_tr) else np.nan,
                             "pooled_held_out_lift": float((sv_.sum() / max(nv_.sum(), 1)) / (Sv / Nv)) if len(sel_tr) else np.nan,
                             "median_training_lift": float(sc_tr.loc[sel_tr, "lift"].median()) if len(sel_tr) else np.nan,
                             "median_held_out_lift": float(np.median(lift_v)) if len(sel_tr) else np.nan,
                             "inside_single_vehicle": int(sg.loc[sel_tr, "items"].map(lambda X: D.col[NV1] in X).sum())})
            for i, kp in zip(sel_tr, kept):
                c = all_sel_counts.setdefault(i, [0, 0])
                c[0] += 1
                c[1] += int(kp)
            # sabit (tam veride secilen) alt gruplarin fold k'daki yonu
            nk, sk = sg.loc[sel_full, f"n_f{k}"].to_numpy(), sg.loc[sel_full, f"s_f{k}"].to_numpy()
            lk = np.divide(sk / np.maximum(nk, 1), Sv / Nv)
            kept_k = ((lk > 1) if direction == "up" else (lk < 1)).astype(int)
            sel_k = sel_full.isin(sel_tr).astype(int)
            kept_in += kept_k
            selected_in += pd.Series(sel_k, index=sel_full)
            # secime duyarli: fold k disarida birakilarak secildi VE fold k'da yonunu korudu
            confirmed_in += pd.Series(sel_k * kept_k, index=sel_full)
        tab["selected_in_training_runs"] = selected_in.to_numpy() if len(sel_full) else []
        tab["held_out_folds_same_direction"] = kept_in.to_numpy() if len(sel_full) else []
        tab["confirmed_on_held_out"] = confirmed_in.to_numpy() if len(sel_full) else []
        # Saglam: 5 fold'un en az 4'unde, o fold'u gormeden secildi ve o fold'da ayni yonde kaldi
        tab["robust"] = tab["confirmed_on_held_out"] >= 4
        tab = tab.sort_values(["robust", "lift"], ascending=[False, direction == "down"])
        tables[name] = tab.drop(columns=["N", "S", "p_up" if direction == "down" else "p_down",
                                         "q_up" if direction == "down" else "q_down"])
        res[name] = {"selected_full": int(len(sel_full)), "robust": int(tab["robust"].sum()),
                     "inside_single_vehicle_full": int(tab["inside_single_vehicle"].sum()),
                     "inside_single_vehicle_robust": int((tab["robust"] & tab["inside_single_vehicle"]).sum())}
    rep = pd.DataFrame(rep_rows)
    for name in ("risk", "protective"):
        r = rep[rep["direction"] == name]
        res[name].update({"selection_aware_pairs": int(r["selected_on_training"].sum()),
                          "selection_aware_kept": int(r["held_out_direction_kept"].sum())})
    res["seconds"] = round(time.time() - t0, 1)
    return sg, full, tables, rep, res


# -----------------------------------------------------------------------------
# B / C. Isik x arac sayisi, baglam x arac sayisi
# -----------------------------------------------------------------------------
def light_by_vehicles(D: AccData):
    single = D.nv == "1"
    lights = [DAYLIGHT, DARK_LIT, DARK_UNLIT, DARK_NL]
    rows = []
    for veh, vm in (("single vehicle", single), ("2+ vehicles", ~single)):
        for lt in lights:
            m = D.has(lt) & vm
            rows.append({"vehicles": veh, "light": lt.split("=", 1)[1], "accidents": int(m.sum()),
                         "serious": int((m & D.serious).sum()),
                         "serious_rate": float(D.serious[m].mean()) if m.sum() else np.nan,
                         "fatal": int((m & D.fatal).sum())})
    tab = pd.DataFrame(rows)
    dark = D.has(DARK_LIT) | D.has(DARK_NL) | D.has(DARK_UNLIT)
    day = D.has(DAYLIGHT)
    known_light = dark | day
    res = {}

    def or_in(x, within):
        t = table2(x, D.serious, within & known_light)
        o, se = or_wald(*t)
        return {"or": o, "ci": [o * np.exp(-1.96 * se), o * np.exp(1.96 * se)], "p": fisher2(t), "table": t}
    res["dark_vs_day_single"] = or_in(dark, single)
    res["dark_vs_day_multi"] = or_in(dark, ~single)
    oi, p = woolf(res["dark_vs_day_single"]["table"], res["dark_vs_day_multi"]["table"])
    res["interaction_dark_x_single"] = {"or_ratio": oi, "p": p}
    nl = D.has(DARK_NL)
    t1 = table2(nl, D.serious, single & (nl | day))
    t2 = table2(nl, D.serious, ~single & (nl | day))
    oi2, p2 = woolf(t1, t2)
    res["interaction_no_lighting_x_single"] = {"or_ratio": oi2, "p": p2, "table_single": t1, "table_multi": t2}
    # Saat etkisi mi isik etkisi mi? Saat dilimine gore katmanli MH OR (karanlik vs gun isigi)
    tp = D.df["Time_period"].astype(str).to_numpy()[D.starts]
    strata = [tp == v for v in sorted(np.unique(tp))]

    def mh(x, within):
        return mantel_haenszel([table2(x, D.serious, within & known_light & s) for s in strata])
    res["dark_time_adjusted_all"] = dict(zip(("or", "p"), mh(dark, np.ones(D.G, bool))))
    res["dark_time_adjusted_single"] = dict(zip(("or", "p"), mh(dark, single)))
    res["dark_time_adjusted_multi"] = dict(zip(("or", "p"), mh(dark, ~single)))
    night = D.has("Time_period=Night (00-06)")
    on_, pn = woolf(table2(night, D.serious, single), table2(night, D.serious, ~single))
    res["interaction_night_x_single"] = {"or_ratio": on_, "p": pn,
                                        "or_single": or_wald(*table2(night, D.serious, single))[0],
                                        "or_multi": or_wald(*table2(night, D.serious, ~single))[0]}
    # Fold'lar arasi tutarlilik (sabit hipotez; istikrar kontrolu)
    res["folds"] = {
        "or_dark_single": per_fold(D, lambda f: or_wald(*table2(dark, D.serious, f & single & known_light))[0]),
        "or_dark_multi": per_fold(D, lambda f: or_wald(*table2(dark, D.serious, f & ~single & known_light))[0]),
        "interaction": per_fold(D, lambda f: woolf(table2(dark, D.serious, f & single & known_light),
                                                   table2(dark, D.serious, f & ~single & known_light))[0])}
    res["folds"]["interaction_gt1"] = int(np.sum(np.asarray(res["folds"]["interaction"]) > 1))
    res["folds"]["or_dark_single_gt1"] = int(np.sum(np.asarray(res["folds"]["or_dark_single"]) > 1))
    res["folds"]["or_dark_multi_gt1"] = int(np.sum(np.asarray(res["folds"]["or_dark_multi"]) > 1))
    return tab, res


def context_by_vehicles(D: AccData) -> pd.DataFrame:
    """Kaza duzeyi baglam item'lari: tek aracli ve cok aracli kazalarda ayri etkiler + etkilesim."""
    single = D.nv == "1"
    rows = []
    for nm in D.names:
        if nm.split("=", 1)[0] not in CONTEXT_FEATURES:
            continue
        x = D.has(nm)
        t1, t2 = table2(x, D.serious, single), table2(x, D.serious, ~single)
        if min(t1[0] + t1[1], t2[0] + t2[1]) < MIN_ACC:
            continue
        o1, o2 = or_wald(*t1)[0], or_wald(*t2)[0]
        oi, pi = woolf(t1, t2)
        rows.append({"item": nm, "acc_single": t1[0] + t1[1], "rate_single_with": t1[0] / (t1[0] + t1[1]),
                     "rate_single_without": t1[2] / (t1[2] + t1[3]), "or_single": o1, "p_single": fisher2(t1),
                     "acc_multi": t2[0] + t2[1], "rate_multi_with": t2[0] / (t2[0] + t2[1]),
                     "rate_multi_without": t2[2] / (t2[2] + t2[3]), "or_multi": o2, "p_multi": fisher2(t2),
                     "or_ratio": oi, "p_interaction": pi})
    out = pd.DataFrame(rows)
    for c in ("p_single", "p_multi", "p_interaction"):
        out[c.replace("p_", "q_")] = bh_adjust(out[c].to_numpy())
    return out.sort_values("p_interaction")


def single_vehicle_modifiers(D: AccData) -> pd.DataFrame:
    """Tek aracli kazalarin icinde ek kosullar (sabit liste: kesif ajanlarinin ve ana kurallarin isaret ettigi)."""
    single = D.nv == "1"
    specs = [("Residential area", ["Area_accident_occured=Residential areas"]),
             ("Residential area + dark, lights lit", ["Area_accident_occured=Residential areas", DARK_LIT]),
             ("Saturday", ["Day_of_week=Saturday"]),
             ("Pedestrian collision", ["Type_of_collision=Collision with pedestrians"]),
             ("Pedestrian collision + no junction", ["Type_of_collision=Collision with pedestrians",
                                                     "Types_of_Junction=No junction"]),
             ("Dark, lights lit", [DARK_LIT]), ("Dark, no lighting", [DARK_NL]),
             ("Night (00-06)", ["Time_period=Night (00-06)"]), ("Driver under 18", ["Age_band_of_driver=Under 18"])]
    base = D.serious.mean()
    rows = []
    for label, items in specs:
        x = D.has(items)
        t = table2(x, D.serious, single)
        tm = table2(x, D.serious, ~single)
        fold_gt = per_fold(D, lambda f: (D.serious[f & single & x].mean() if (f & single & x).any() else np.nan)
                           > D.serious[f & single & ~x].mean())
        rows.append({"subgroup_in_single_vehicle": label, "items": " AND ".join(items),
                     "accidents": t[0] + t[1], "serious": t[0], "serious_rate": t[0] / max(t[0] + t[1], 1),
                     "rest_of_single_vehicle_rate": t[2] / (t[2] + t[3]), "lift_vs_all_accidents": (t[0] / max(t[0] + t[1], 1)) / base,
                     "or_vs_rest_of_single": or_wald(*t)[0], "p": fisher2(t),
                     "folds_higher_than_rest": int(np.nansum(fold_gt)),
                     "same_items_in_multi_vehicle_rate": tm[0] / max(tm[0] + tm[1], 1),
                     "same_items_in_multi_vehicle_accidents": tm[0] + tm[1],
                     "rest_of_multi_vehicle_rate": tm[2] / (tm[2] + tm[3])})
    out = pd.DataFrame(rows)
    out["q"] = bh_adjust(out["p"].to_numpy())
    return out


# -----------------------------------------------------------------------------
# D. Siddet basamagi
# -----------------------------------------------------------------------------
def severity_ladder(D: AccData) -> pd.DataFrame:
    specs = [("Single vehicle", [NV1]), ("Dark, lights lit", [DARK_LIT]), ("Dark, no lighting", [DARK_NL]),
             ("Dark, lights lit + single vehicle", [DARK_LIT, NV1]), ("Driver under 18", ["Age_band_of_driver=Under 18"])]
    rows = []
    for label, items in specs:
        x = D.has(items)
        ts = table2(x, D.serious)
        tf = table2(x, D.fatal, D.serious)                     # sadece ciddi kazalar icinde
        f_s = per_fold(D, lambda f: or_wald(*table2(x, D.serious, f))[0])
        f_f = per_fold(D, lambda f: or_wald(*table2(x, D.fatal, f & D.serious))[0])
        rows.append({"condition": label, "items": " AND ".join(items), "accidents": ts[0] + ts[1],
                     "p_serious_with": ts[0] / (ts[0] + ts[1]), "p_serious_without": ts[2] / (ts[2] + ts[3]),
                     "or_serious": or_wald(*ts)[0], "p_value_serious": fisher2(ts),
                     "folds_or_serious_gt1": int(np.sum(np.asarray(f_s) > 1)),
                     "serious_accidents_with": tf[0] + tf[1], "fatal_with": tf[0],
                     "p_fatal_given_serious_with": tf[0] / max(tf[0] + tf[1], 1),
                     "p_fatal_given_serious_without": tf[2] / (tf[2] + tf[3]),
                     "or_fatal_given_serious": or_wald(*tf)[0], "p_value_fatal_given_serious": fisher2(tf),
                     "folds_or_fatal_given_serious_gt1": int(np.sum(np.asarray(f_f) > 1)),
                     "p_fatal_with": float(D.fatal[x].mean()),    # butun Fatal kazalar Serious'tur
                     "p_fatal_without": float(D.fatal[~x].mean())})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# E. Arac sayisina gore katmanli etkiler
# -----------------------------------------------------------------------------
def stratified_effects(D: AccData) -> pd.DataFrame:
    specs = [("Lorry (11-40 q)", [[LORRIES[0]]]), ("Lorry (41-100 q)", [[LORRIES[1]]]),
             ("Long lorry", [[LORRIES[2]]]), ("Any lorry", [[l] for l in LORRIES]),
             ("Driver under 18", [["Age_band_of_driver=Under 18"]])]
    strata = nv_strata(D)
    rows = []
    for label, alternatives in specs:
        x = np.logical_or.reduce([D.has(a) for a in alternatives])
        t = table2(x, D.serious)
        or_mh, p_mh = mantel_haenszel([table2(x, D.serious, s) for s in strata])
        f_mh = per_fold(D, lambda f: mantel_haenszel([table2(x, D.serious, s & f) for s in strata])[0])
        rows.append({"condition": label, "accidents": t[0] + t[1], "serious_rate": t[0] / (t[0] + t[1]),
                     "rate_without": t[2] / (t[2] + t[3]), "crude_or": or_wald(*t)[0], "crude_p": fisher2(t),
                     "share_single_vehicle": float((D.nv[x] == "1").mean()),
                     "or_adjusted_for_vehicles": or_mh, "p_adjusted": p_mh,
                     "folds_adjusted_or_gt1": int(np.sum(np.asarray(f_mh) > 1)),
                     "folds_adjusted_or": [round(float(v), 3) for v in f_mh]})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# F. Kaza duzeyi baglam ciftlerinde etkilesim taramasi (+ secime duyarli tekrar)
# -----------------------------------------------------------------------------
def interaction_scan(D: AccData):
    items = [nm for nm in D.names if nm.split("=", 1)[0] in ACCIDENT_LEVEL_FEATURES]
    masks = {nm: D.has(nm) for nm in items}

    def cells(a, b, within):
        out = []
        for xa, xb in ((a, b), (a, ~b), (~a, b), (~a, ~b)):
            m = within & xa & xb
            out.append((int((m & D.serious).sum()), int((m & ~D.serious).sum())))
        return out

    def scan(within):
        rows = []
        for i, j in combinations(items, 2):
            if i.split("=", 1)[0] == j.split("=", 1)[0]:
                continue
            c = cells(masks[i], masks[j], within)
            if min(s + n for s, n in c) < MIN_ACC:
                continue
            (s11, n11), (s10, n10), (s01, n01), (s00, n00) = c
            # B'li ve B'siz katmanlarda A'nin OR'u -> oran = etkilesim OR'u
            oi, p = woolf((s11, n11, s01, n01), (s10, n10, s00, n00))
            rows.append({"item_a": i, "item_b": j, "rate_ab": s11 / (s11 + n11), "rate_a_only": s10 / (s10 + n10),
                         "rate_b_only": s01 / (s01 + n01), "rate_neither": s00 / (s00 + n00),
                         "acc_ab": s11 + n11, "or_interaction": oi, "p": p})
        r = pd.DataFrame(rows)
        r["q"] = bh_adjust(r["p"].to_numpy())
        return r
    full = scan(np.ones(D.G, bool)).sort_values("p").reset_index(drop=True)
    # Secime duyarli: egitim fold'larinda en kucuk p'li 10 cift -> held-out fold'da yon
    rep = []
    for k in D.folds:
        tr = scan(D.fold != k).sort_values("p").head(10)
        for r in tr.itertuples(index=False):
            c = cells(masks[r.item_a], masks[r.item_b], D.fold == k)
            if min(s + n for s, n in c) == 0:
                continue
            (s11, n11), (s10, n10), (s01, n01), (s00, n00) = c
            oi = woolf((s11, n11, s01, n01), (s10, n10, s00, n00))[0]
            rep.append({"held_out_fold": k, "item_a": r.item_a, "item_b": r.item_b, "training_or": r.or_interaction,
                        "training_q": r.q, "held_out_or": oi,
                        "same_direction": bool(np.sign(np.log(oi)) == np.sign(np.log(r.or_interaction)))})
    return full, pd.DataFrame(rep)


# -----------------------------------------------------------------------------
# H. Satir mi kaza mi? Arac sayisina gore satir / kaza sayimi
# -----------------------------------------------------------------------------
def unit_by_vehicles(D: AccData) -> pd.DataFrame:
    """Arac sayisina gore: kaza, satir, kaza basina satir, Serious orani (kaza ve satir sayiminda).
    Cok aracli (cogunlukla hafif) kazalar satir sayiminda birden fazla kez sayildigi icin taban orani dusurur."""
    row_ser = (D.df["target"].astype(str) == SER).to_numpy()
    row_nv = D.df[NV_FEATURE].astype(str).to_numpy()
    groups = [("1", lambda v: v == "1"), ("2", lambda v: v == "2"), ("3", lambda v: v == "3"),
              ("4+", lambda v: ~np.isin(v, ["1", "2", "3"])), ("all", lambda v: np.ones(len(v), bool))]
    rows = []
    for label, fn in groups:
        am, rm = fn(D.nv), fn(row_nv)
        rows.append({"vehicles": label, "accidents": int(am.sum()), "rows": int(rm.sum()),
                     "rows_per_accident": float(rm.sum() / max(am.sum(), 1)),
                     "share_of_accidents": float(am.mean()), "share_of_rows": float(rm.mean()),
                     "serious_accidents": int((am & D.serious).sum()), "serious_rate_accidents": float(D.serious[am].mean()),
                     "serious_rows": int((rm & row_ser).sum()), "serious_rate_rows": float(row_ser[rm].mean())})
    return pd.DataFrame(rows)


ROW_RUN, ACC_RUN = H.DEFAULT_RUNS["row"], H.DEFAULT_RUNS["accident"]
GROUPED = "accident-grouped"


def unit_cross_measurement(D: AccData):
    """Secim birimi x olcum birimi: satir sayimiyla ve kaza sayimiyla secilen kurallar (iki kosunun kaza bazli
    cross-fit'i, X -> Serious), ayni held-out fold'da hem kazada hem satirda olculur. Kendi biriminde olculen lift,
    kosunun crossfit_rules.csv'sindeki val_lift ile ayni olmali (kontrol)."""
    row_ser = (D.df["target"].astype(str) == SER).to_numpy()
    row_fold = np.repeat(D.fold, D.sizes)
    pairs = []
    for run, sel_unit in ((ROW_RUN, "row"), (ACC_RUN, "accident")):
        path = Path(C.OUTPUT_DIR) / run / "crossfit_rules.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run huseyin_association_rules.py --unit {sel_unit} first.")
        cr = pd.read_csv(path, encoding="utf-8-sig")
        cr = cr[(cr["scheme"] == GROUPED) & (cr["target"] == f"target={SER}")]
        for r in cr.itertuples(index=False):
            cols = [D.col[i] for i in r.antecedent.split(" AND ")]
            xr = np.logical_and.reduce(D.B[:, cols], axis=1)
            xa = H.unit_any(xr, D.starts)
            fa, fr = D.fold == r.fold, row_fold == r.fold
            lift_a = D.serious[fa & xa].mean() / D.serious[fa].mean() if (fa & xa).any() else np.nan
            lift_r = row_ser[fr & xr].mean() / row_ser[fr].mean() if (fr & xr).any() else np.nan
            own = lift_r if sel_unit == "row" else lift_a
            if not np.isclose(own, r.val_lift, rtol=1e-4, atol=1e-6):
                raise AssertionError(f"{run} fold {r.fold} {r.antecedent}: recomputed lift {own} != {r.val_lift}")
            pairs.append({"selected_by": sel_unit, "fold": int(r.fold), "antecedent": r.antecedent,
                          "has_single_vehicle": NV1 in r.antecedent.split(" AND "),
                          "disc_lift": r.disc_lift, "held_out_lift_accidents": lift_a, "held_out_lift_rows": lift_r,
                          "held_out_accidents_X": int((fa & xa).sum()), "held_out_rows_X": int((fr & xr).sum())})
    p = pd.DataFrame(pairs)
    summ = []
    for sel in ("row", "accident"):
        s = p[p["selected_by"] == sel]
        for meas, col in (("accidents", "held_out_lift_accidents"), ("rows", "held_out_lift_rows")):
            summ.append({"selected_by": sel, "measured_in": meas, "rule_fold_pairs": int(len(s)),
                         "distinct_rules": int(s["antecedent"].nunique()),
                         "share_with_single_vehicle": float(s["has_single_vehicle"].mean()),
                         "share_lift_gt1": float((s[col] > 1).mean()), "median_disc_lift": float(s["disc_lift"].median()),
                         "median_held_out_lift": float(s[col].median())})
    return p, pd.DataFrame(summ)


# -----------------------------------------------------------------------------
# G. Veri tutarliligi
# -----------------------------------------------------------------------------
def cramers_v(x, y) -> float:
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    c2 = chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(c2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))


def data_consistency(D: AccData):
    df = D.df
    multi = D.sizes > 1
    rows = []
    for f in D.feats + ["severity_original"]:
        v = df[f].astype(str).to_numpy()
        varies = pd.Series(v).groupby(D.groups).nunique().to_numpy() > 1
        # Satirlar rastgele dagitilsaydi: m satirli bir kazanin hepsinin ayni degeri tasima olasiligi sum_v p_v^m
        p = pd.Series(v).value_counts(normalize=True).to_numpy()
        expected = 1 - np.mean([np.sum(p ** m) for m in D.sizes[multi]])
        rows.append({"column": f, "accident_key_column": f in ("Day_of_week", "Time_period", "Light_conditions",
                                                              "Weather_conditions", "Road_surface_conditions",
                                                              NV_FEATURE),
                     "share_multi_row_accidents_varying": float(varies[multi].mean()),
                     "expected_if_rows_were_random": float(expected)})
    var = pd.DataFrame(rows)
    var["ratio_to_random"] = var["share_multi_row_accidents_varying"] / var["expected_if_rows_were_random"]
    nv_row = df[NV_FEATURE].astype(str)
    vwv = df["Type_of_collision"].astype(str) == "Vehicle with vehicle collision"
    age = df["Age_band_of_driver"].astype(str)
    exp = df["Driving_experience"].astype(str)
    sex = df["Sex_of_driver"].astype(str)
    u18 = age == "Under 18"
    long_exp = exp.isin(["5-10yr", "Above 10yr"])
    known = (age != "Missing") & ~exp.isin(["Missing", "Unknown", "unknown", "Rare"])
    facts = {
        "vwv_share_single_vehicle_rows": float(vwv[nv_row == "1"].mean()),
        "vwv_share_multi_vehicle_rows": float(vwv[nv_row != "1"].mean()),
        "single_vehicle_rows": int((nv_row == "1").sum()),
        "single_vehicle_rows_with_vwv": int((vwv & (nv_row == "1")).sum()),
        "age_missing_share_female": float((age[sex == "Female"] == "Missing").mean()),
        "age_missing_share_male": float((age[sex == "Male"] == "Missing").mean()),
        "under18_rows_with_5plus_years_experience": float(long_exp[u18 & known].mean()),
        "all_rows_with_5plus_years_experience": float(long_exp[known].mean()),
        "cramers_v_age_experience": cramers_v(age[known], exp[known]),
        "cramers_v_weather_surface": cramers_v(df["Weather_conditions"].astype(str), df["Road_surface_conditions"].astype(str)),
        "cramers_v_light_time": cramers_v(df["Light_conditions"].astype(str), df["Time_period"].astype(str)),
        "cramers_v_collision_vehicles": cramers_v(df["Type_of_collision"].astype(str), nv_row),
    }
    # Yas bilgisi eksik kazalar daha az mi ciddi? (arac sayisina gore katmanli)
    age_missing = H.unit_any((age == "Missing").to_numpy(), D.starts)
    t = table2(age_missing, D.serious)
    or_mh, p_mh = mantel_haenszel([table2(age_missing, D.serious, s) for s in nv_strata(D)])
    facts.update({"age_missing_accidents": t[0] + t[1], "age_missing_serious_rate": t[0] / (t[0] + t[1]),
                  "age_recorded_serious_rate": t[2] / (t[2] + t[3]), "age_missing_or_adjusted": or_mh,
                  "age_missing_p_adjusted": p_mh,
                  "age_missing_folds_or_lt1": int(np.sum(np.asarray(per_fold(D, lambda f: mantel_haenszel(
                      [table2(age_missing, D.serious, s & f) for s in nv_strata(D)])[0])) < 1))})
    return var.sort_values("ratio_to_random", ascending=False), facts


# -----------------------------------------------------------------------------
# Grafikler
# -----------------------------------------------------------------------------
def plot_light(tab: pd.DataFrame, base: float, path: Path) -> None:
    t = tab[tab["accidents"] >= 10]
    lights = [lt for lt in ["Daylight", "Darkness - lights lit", "Darkness - no lighting"] if lt in set(t["light"])]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    w = 0.38
    for i, veh in enumerate(["single vehicle", "2+ vehicles"]):
        sub = t[t["vehicles"] == veh].set_index("light").reindex(lights)
        x = np.arange(len(lights)) + (i - 0.5) * w
        ax.bar(x, sub["serious_rate"], width=w, color=COLORS["series"][i], label=veh)
        for xi, (r, n, s) in zip(x, zip(sub["serious_rate"], sub["accidents"], sub["serious"])):
            ax.text(xi, r + 0.01, f"{r:.0%}\n{int(s)}/{int(n)}", ha="center", va="bottom", fontsize=8,
                    color=COLORS["muted"])
    ax.axhline(base, ls="--", lw=1, color=COLORS["text"], label=f"all accidents {base:.0%}")
    ax.set_xticks(np.arange(len(lights)), lights)
    ax.set_ylabel("Serious accidents (share)")
    ax.set_ylim(0, max(0.8, t["serious_rate"].max() * 1.25))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Serious rate by light and number of vehicles (development accidents)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    save_fig(fig, path)


def plot_ladder(lad: pd.DataFrame, path: Path) -> None:
    lad = lad[lad["condition"].isin(["Single vehicle", "Dark, lights lit", "Dark, lights lit + single vehicle"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    y = np.arange(len(lad))
    for ax, (w_, wo, title) in zip(axes, [("p_serious_with", "p_serious_without", "P(serious accident)"),
                                          ("p_fatal_given_serious_with", "p_fatal_given_serious_without",
                                           "P(fatal | serious accident)")]):
        ax.barh(y + 0.2, lad[w_], height=0.38, color=COLORS["series"][0], label="with condition")
        ax.barh(y - 0.2, lad[wo], height=0.38, color=COLORS["series"][2], label="without")
        for yi, a, b in zip(y, lad[w_], lad[wo]):
            ax.text(a, yi + 0.2, f" {a:.1%}", va="center", fontsize=8)
            ax.text(b, yi - 0.2, f" {b:.1%}", va="center", fontsize=8, color=COLORS["muted"])
        ax.set_title(title, fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_xlim(0, max(lad[w_].max(), lad[wo].max()) * 1.35)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, lad["condition"], fontsize=9)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Severity ladder: what makes an accident serious vs. what makes a serious accident fatal",
                 fontsize=11, fontweight="bold")
    save_fig(fig, path)


def plot_consistency(var: pd.DataFrame, path: Path) -> None:
    v = var[var["column"] != "severity_original"].sort_values("share_multi_row_accidents_varying")
    v = pd.concat([v, var[var["column"] == "severity_original"]])
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(v) + 1.4))
    y = np.arange(len(v))
    ax.barh(y, v["share_multi_row_accidents_varying"], height=0.6,
            color=[COLORS["series"][1] if k else COLORS["series"][0] for k in v["accident_key_column"]])
    ax.scatter(v["expected_if_rows_were_random"], y, marker="|", s=120, color=COLORS["text"], zorder=3,
               label="expected if rows were random")
    ax.set_yticks(y, v["column"], fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("Multi-row accidents in which the column has more than one value")
    ax.set_title("Within-accident variation (accident-key columns are constant by construction)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    save_fig(fig, path)


# -----------------------------------------------------------------------------
# Ana akis
# -----------------------------------------------------------------------------
def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def run(run_name: str = DEFAULT_RUN, overwrite: bool = False) -> dict:
    H.check_run_name(run_name)
    out = Path(C.OUTPUT_DIR) / run_name
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists (use --overwrite).")
    t0 = time.time()
    D = AccData()
    if out.exists():
        shutil.rmtree(out)
    (out / "figures").mkdir(parents=True)
    set_plot_style()
    base = float(D.serious.mean())
    print(f"Development accidents: {D.G:,} (Serious {int(D.serious.sum())}, Fatal {int(D.fatal.sum())}); "
          f"holdout rows NOT used: {D.info['n_holdout_not_used']:,}")

    sg, full, sub_tabs, sub_rep, sub_res = subgroup_discovery(D)
    print(f"  [A] subgroups: family {sub_res['family_size']:,}; risk {sub_res['risk']}; "
          f"protective {sub_res['protective']} ({sub_res['seconds']} s)")
    for name, tab in sub_tabs.items():
        H.save_csv(tab, out / f"subgroups_{name}.csv")
    H.save_csv(sub_rep, out / "subgroups_replication.csv")

    light_tab, light_res = light_by_vehicles(D)
    H.save_csv(light_tab, out / "light_by_vehicles.csv")
    plot_light(light_tab, base, out / "figures" / "light_by_vehicles.png")
    ctx_tab = context_by_vehicles(D)
    H.save_csv(ctx_tab, out / "context_by_vehicles.csv")
    mod_tab = single_vehicle_modifiers(D)
    H.save_csv(mod_tab, out / "single_vehicle_modifiers.csv")
    print("  [B/C] light x vehicles, context x vehicles, single-vehicle modifiers")

    ladder = severity_ladder(D)
    H.save_csv(ladder, out / "severity_ladder.csv")
    plot_ladder(ladder, out / "figures" / "severity_ladder.png")
    strat = stratified_effects(D)
    H.save_csv(strat, out / "stratified_effects.csv")
    print("  [D/E] severity ladder, vehicle-count adjusted effects")

    inter, inter_rep = interaction_scan(D)
    H.save_csv(inter, out / "interaction_scan.csv")
    H.save_csv(inter_rep, out / "interaction_scan_replication.csv")
    print(f"  [F] interaction scan: {len(inter)} accident-level pairs, {int((inter['q'] < ALPHA).sum())} with q < {ALPHA}")

    H.save_csv(unit_by_vehicles(D), out / "unit_by_vehicles.csv")
    xm_pairs, xm = unit_cross_measurement(D)
    H.save_csv(xm_pairs, out / "unit_cross_measurement_pairs.csv")
    H.save_csv(xm, out / "unit_cross_measurement.csv")
    print("  [H] unit comparison: " + "; ".join(f"{r.selected_by}->{r.measured_in} {r.share_lift_gt1:.0%}"
                                                 for r in xm.itertuples()))
    var, dq = data_consistency(D)
    H.save_csv(var, out / "within_accident_variation.csv")
    plot_consistency(var, out / "figures" / "within_accident_variation.png")
    print("  [G] data consistency")

    fatal_rule = D.has([DARK_LIT, NV1])
    summary = {
        "run_name": run_name, "created_at": datetime.now(timezone.utc).isoformat(),
        "unit": H.UNIT_DEFINITIONS["accident"], "split": D.info,
        "development": {"accidents": D.G, "rows": int(len(D.df)), "serious_accidents": int(D.serious.sum()),
                        "fatal_accidents": int(D.fatal.sum()), "serious_rate": base,
                        "fatal_rate": float(D.fatal.mean())},
        "settings": {"min_accidents": MIN_ACC, "max_conditions": MAX_LEN, "risk_lift": RISK_LIFT,
                     "protective_lift": PROT_LIFT, "alpha": ALPHA},
        "subgroups": sub_res,
        "light_by_vehicles": light_res,
        "fatal_rule_coverage": {"fatal_accidents_covered": int((fatal_rule & D.fatal).sum()),
                                "fatal_accidents": int(D.fatal.sum())},
        "interaction_scan": {"pairs": int(len(inter)), "q_lt_alpha": int((inter["q"] < ALPHA).sum()),
                             "p_lt_alpha": int((inter["p"] < ALPHA).sum()),
                             "replication_pairs": int(len(inter_rep)),
                             "replication_same_direction": int(inter_rep["same_direction"].sum()) if len(inter_rep) else 0},
        "data_consistency": dq,
        "caveat": ("Exploratory. Hypotheses in sections B-E were written after looking at the development data; "
                   "fold agreement there is a stability check, not an independent confirmation. Sections A and F "
                   "use selection-aware replication (select on 4 folds, measure on the 5th)."),
        "source_hashes": {n: H.sha256_file(ROOT / n) for n in
                          ["experiments/huseyin_association_insights.py", "experiments/huseyin_association_rules.py",
                           "src/association.py", "src/preprocessing.py", "config.py"]},
    }
    H.write_json(out / "insights.json", to_jsonable(summary))
    print(f"Done in {time.time() - t0:.0f} s -> {out}")
    return {"out": out, "summary": summary}


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Huseyin: accident-level exploratory associations (development only)")
    ap.add_argument("--run-name", default=DEFAULT_RUN)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    run(a.run_name, a.overwrite)
