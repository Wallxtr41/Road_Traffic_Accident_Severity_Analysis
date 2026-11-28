"""
association.py - Birliktelik kurallari: Apriori + Multiple Minimum Support (chap4 & chap7)
==========================================================================================
Her kaza bir "sepet", her kosul bir "item" olarak dusunulur:
    {Light_conditions=Darkness - no lighting, Number_of_vehicles_involved=1, ...}

Aranan kurallar:   X  ->  hedef     (orn. {Karanlik, Tek arac} -> Serious)

Olculer (N = toplam kaza):
    support(X->T)    = count(X ve T) / N          kural verinin ne kadarinda goruluyor
    confidence(X->T) = count(X ve T) / count(X)   X varken T'nin gorulme orani
    lift(X->T)       = confidence / P(T)          > 1: X riski artiriyor, = 1: iliski yok
    target_coverage  = count(X ve T) / count(T)   hedef kazalarin yuzde kaci bu kurala uyuyor

APRIORI PRENSIBI: Bir itemset nadirse, onu iceren daha buyuk itemset'ler de nadirdir.
    -> Seviye seviye ilerlenir (1'li, 2'li, 3'lu ...) ve nadir bulunanlarin
       ust kumeleri hic denenmez (asagidaki _apriori_with_target fonksiyonu).

MULTIPLE MINIMUM SUPPORT (Liu vd., 1999):
    Her item'in kendi esigi var:  MIS(i) = max(beta * support(i), mis_floor)
    Bir itemset'in esigi = icindeki item'larin MIS degerlerinin en kucugu.
    Boylece nadir item'lar (orn. Fatal) icin esik dusuk, sik item'lar icin yuksek olur.
    Uygulama: once tum esiklerin en kucugu (LS) ile Apriori calisir, sonra her itemset
    kendi esigine gore filtrelenir (MMS'in tanimiyla birebir ayni sonucu verir).

ISTATISTIKSEL TEST: Her kural icin tek yonlu Fisher exact testi (X, T ile pozitif iliskili mi?)
    + Benjamini-Hochberg duzeltmesi (binlerce kural test edildigi icin).

Ciktilar: outputs/<RUN_NAME>/association/
"""
from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .preprocessing import ProcessedData
from .utils import (COLORS, bh_adjust, header, log, save_fig, save_table, save_text, select_features,
                    set_plot_style)


# -----------------------------------------------------------------------------
# 1. Islem (transaction) matrisi
# -----------------------------------------------------------------------------
def build_items(df: pd.DataFrame, feats, exclude_values=()) -> tuple[np.ndarray, list[str]]:
    """Her (ozellik = deger) cifti bir item olur. Doner: (n x m) bool matris ve item adlari."""
    cols, names = [], []
    for f in feats:
        for v in sorted(df[f].astype(str).unique()):
            if v in exclude_values:
                continue
            cols.append((df[f].astype(str) == v).values)
            names.append(f"{f}={v}")
    return np.column_stack(cols), names


# -----------------------------------------------------------------------------
# 2. Apriori (hedef item'i iceren itemset'ler icin)
# -----------------------------------------------------------------------------
def _apriori_with_target(B: np.ndarray, target: np.ndarray, min_count: int, max_len: int, item_feature):
    """X u {T} seklindeki SIK itemset'leri bulur (X: en fazla max_len item).
    Sayim sadece T'nin gerceklestigi satirlarda yapilir: count(X u T) = count_{T satirlari}(X).
    Doner: {X (item indeksleri tuple'i): count(X u T)}"""
    TB = B[target]                       # sadece hedef satirlari
    frequent = {}
    # Seviye 1
    counts1 = TB.sum(axis=0)
    level = {(i,): int(c) for i, c in enumerate(counts1) if c >= min_count}
    frequent.update(level)
    k = 1
    while level and k < max_len:
        k += 1
        prev = sorted(level)
        prev_set = set(prev)
        candidates = []
        # JOIN: ilk k-2 elemani ayni olan iki (k-1)'li itemset birlesir
        for a_i in range(len(prev)):
            a = prev[a_i]
            for b_i in range(a_i + 1, len(prev)):
                b = prev[b_i]
                if a[:-1] != b[:-1]:
                    break
                cand = a + (b[-1],)
                # Ayni ozellikten iki deger ayni kazada olamaz (orn. Day=Mon ve Day=Fri)
                if item_feature[cand[-1]] == item_feature[cand[-2]] or \
                        len({item_feature[i] for i in cand}) < len(cand):
                    continue
                # PRUNE (Apriori prensibi): tum (k-1)'li alt kumeler sik olmali
                if all(sub in prev_set for sub in combinations(cand, k - 1)):
                    candidates.append(cand)
        # SAYIM
        level = {}
        for cand in candidates:
            c = int(np.logical_and.reduce(TB[:, cand], axis=1).sum())
            if c >= min_count:
                level[cand] = c
        frequent.update(level)
    return frequent


def mine_rules(B, names, target_vec, target_name, settings, item_support_all=None) -> tuple[pd.DataFrame, dict]:
    """Hedef icin tum aday kurallari bulur, olculeri ve testleri hesaplar (henuz filtrelemeden)."""
    N = len(target_vec)
    n_T = int(target_vec.sum())
    p_T = n_T / N
    item_feature = [nm.split("=", 1)[0] for nm in names]
    sup_items = B.mean(axis=0) if item_support_all is None else item_support_all

    # --- Esikler (MIS) ---
    use_mms = settings.get("use_multiple_min_support", True)
    overrides = settings.get("mis_overrides", {}) or {}
    if use_mms:
        beta, floor = settings["mis_beta"], settings["mis_floor"]
        mis_items = np.maximum(beta * sup_items, floor)
        for i, nm in enumerate(names):
            if nm in overrides:
                mis_items[i] = overrides[nm]
        mis_target = overrides.get(target_name, max(beta * p_T, floor))
        LS = min(mis_items.min(), mis_target)
    else:
        mis_items = np.full(len(names), settings["min_support"])
        mis_target = settings["min_support"]
        LS = settings["min_support"]
    min_count = max(1, int(np.ceil(LS * N)))

    freq = _apriori_with_target(B, target_vec, min_count, settings["max_antecedent_len"], item_feature)
    if not freq:
        return pd.DataFrame(), {"N": N, "n_target": n_T, "LS": LS, "candidates": 0}

    rows = []
    for X, c_XT in freq.items():
        c_X = int(np.logical_and.reduce(B[:, X], axis=1).sum())
        thr = min(mis_items[list(X)].min(), mis_target)
        rows.append({"items": X, "count_X": c_X, "count_XT": c_XT, "mis_threshold": thr})
    r = pd.DataFrame(rows)
    r["antecedent"] = r["items"].map(lambda X: " AND ".join(names[i] for i in X))
    r["consequent"] = target_name
    r["n_conditions"] = r["items"].map(len)
    r["support"] = r["count_XT"] / N
    r["confidence"] = r["count_XT"] / r["count_X"]
    r["lift"] = r["confidence"] / p_T
    r["coverage"] = r["count_X"] / N
    r["target_coverage"] = r["count_XT"] / n_T
    # Fisher exact (tek yonlu): P(count(X u T) >= gozlenen | X ve T bagimsiz)
    r["p_value"] = hypergeom.sf(r["count_XT"] - 1, N, n_T, r["count_X"])
    r["p_adj_BH"] = bh_adjust(r["p_value"].values)
    r["significant"] = r["p_adj_BH"] < settings.get("alpha", 0.05)
    # Improvement: kural, kendi alt kurallarindan (ve P(T)'den) ne kadar daha iyi?
    conf = dict(zip(r["items"], r["confidence"]))
    def improvement(X):
        subs = [p_T] + [conf[s] for k in range(1, len(X)) for s in combinations(X, k) if s in conf]
        return conf[X] - max(subs)
    r["improvement"] = r["items"].map(improvement)
    r["passes_support"] = r["support"] >= r["mis_threshold"] - 1e-12
    r["passes_single_min_support"] = r["support"] >= settings.get("min_support", 0.01) - 1e-12
    meta = {"N": N, "n_target": n_T, "p_target": p_T, "LS": LS, "min_count": min_count,
            "mis_target": mis_target, "candidates": len(r)}
    return r, meta


def filter_rules(r: pd.DataFrame, settings) -> pd.DataFrame:
    if r.empty:
        return r
    m = (r["passes_support"] & (r["confidence"] >= settings["min_confidence"]) &
         (r["lift"] >= settings["min_lift"]) & (r["improvement"] >= settings["min_improvement"]) &
         (r["count_X"] >= settings.get("min_antecedent_count", 0)))
    if settings.get("only_significant"):
        m &= r["significant"]
    return r[m].sort_values(settings.get("sort_by", "lift"), ascending=False)


OUT_COLS = ["antecedent", "consequent", "n_conditions", "support", "confidence", "lift", "coverage",
            "target_coverage", "count_X", "count_XT", "improvement", "mis_threshold", "p_value", "p_adj_BH",
            "significant"]


# -----------------------------------------------------------------------------
# 3. Ana fonksiyon
# -----------------------------------------------------------------------------
def run_association(data: ProcessedData, settings: dict, out_dir, cluster_labels=None) -> dict:
    header("ASSOCIATION RULES - Apriori with multiple minimum support")
    set_plot_style()
    df = data.df
    exclude = ("Missing", "Rare") if settings.get("exclude_missing_items", True) else ()
    feats = select_features(data.feature_cols, settings.get("features"), where="ASSOCIATION")
    B, names = build_items(df, feats, exclude)
    log(f"Features used ({len(feats)}): {', '.join(feats)}")
    log(f"Transactions: {len(df):,} | items: {len(names)} | max antecedent length: "
        f"{settings['max_antecedent_len']} | MMS: {settings.get('use_multiple_min_support', True)}")

    summary, results = [], {}
    for col, value in settings["targets"]:
        if col not in df.columns:
            log(f"  ! Target column '{col}' not found, skipped")
            continue
        tname = f"{col}={value}"
        tvec = (df[col].astype(str) == value).values
        if not tvec.any():
            log(f"  ! No rows with {tname}, skipped")
            continue
        log(f"  -> mining rules for {tname} ({tvec.sum():,} rows, {tvec.mean():.2%}) ...")
        cand, meta = mine_rules(B, names, tvec, tname, settings)
        rules = filter_rules(cand, settings)
        safe = tname.replace("=", "_").replace(" ", "_")
        if not cand.empty:
            save_table(cand[OUT_COLS + ["passes_support"]].round(5), out_dir / f"all_candidate_rules_{safe}.csv")
        save_table(rules[OUT_COLS].round(5) if not rules.empty else rules, out_dir / f"rules_{safe}.csv")
        top = rules.head(settings["top_n"])
        results[tname] = {"rules": rules, "candidates": cand, "meta": meta}

        # Tek esik vs MMS karsilastirmasi (yorum icin)
        n_single = int(filter_rules(cand.assign(passes_support=cand["passes_single_min_support"]),
                                    settings).shape[0]) if not cand.empty else 0
        summary += [f"TARGET: {tname}",
                    f"  rows with target: {meta['n_target']:,} ({meta['n_target'] / meta['N']:.2%})",
                    f"  mining threshold LS = {meta['LS']:.4f} (>= {meta.get('min_count', 0)} accidents)"
                    + (f", MIS(target) = {meta.get('mis_target', 0):.4f}" if settings.get('use_multiple_min_support', True) else ""),
                    f"  candidate rules: {meta['candidates']:,} -> after filters: {len(rules):,} "
                    f"(significant after BH: {int(rules['significant'].sum()) if len(rules) else 0})",
                    f"  with a single min_support = {settings.get('min_support', 0.01)} instead: {n_single} rules", ""]
        for i, rr in enumerate(top.itertuples(index=False), 1):
            summary.append(f"  {i:2d}. {rr.antecedent}\n      -> {tname} | support {rr.support:.3%} | "
                           f"confidence {rr.confidence:.1%} | lift {rr.lift:.2f} | n = {rr.count_X} | "
                           f"p_adj = {rr.p_adj_BH:.3g}")
        summary.append("")
        if len(top):
            _plot_top_rules(top.head(15), tname, out_dir / "figures" / f"top_rules_{safe}.png")

    # --- Kume bazli kurallar ---
    if settings.get("per_cluster") and cluster_labels is not None:
        summary += _per_cluster_rules(df, feats, exclude, settings, cluster_labels, results, out_dir)

    text = "\n".join(summary)
    save_text(text, out_dir / "association_summary.txt")
    log("\n" + text)
    return results


def _per_cluster_rules(df, feats, exclude, settings, labels, whole_results, out_dir) -> list[str]:
    """Kumar & Toshniwal (2015): once kumele, sonra her kumede kural cikar.
    Tum veride gorunmeyen ama bir kumede guclu olan kurallar 'new_vs_whole_data' olarak isaretlenir."""
    labels = np.asarray(labels)
    lines = ["PER-CLUSTER RULES (K-modes clusters)", "=" * 60]
    col, value = settings["targets"][0]
    tname = f"{col}={value}"
    whole = whole_results.get(tname, {}).get("rules", pd.DataFrame())
    whole_set = set(whole["antecedent"]) if len(whole) else set()
    whole_lift = dict(zip(whole["antecedent"], whole["lift"])) if len(whole) else {}
    all_rows = []
    for c in sorted(np.unique(labels)):
        sub = df[labels == c].reset_index(drop=True)
        tvec = (sub[col].astype(str) == value).values
        if tvec.sum() < 10:
            continue
        B, names = build_items(sub, feats, exclude)
        cand, meta = mine_rules(B, names, tvec, tname, settings)
        rules = filter_rules(cand, settings)
        if rules.empty:
            lines.append(f"Cluster {c}: no rules passed the filters")
            continue
        rules = rules.assign(cluster=int(c), cluster_n=len(sub), cluster_target_rate=tvec.mean(),
                             new_vs_whole_data=~rules["antecedent"].isin(whole_set),
                             lift_in_whole_data=rules["antecedent"].map(whole_lift))
        all_rows.append(rules)
        top = rules.head(settings.get("per_cluster_top_n", 10))
        lines.append(f"Cluster {c}: n = {len(sub):,}, {tname} rate = {tvec.mean():.1%}, rules = {len(rules)} "
                     f"({int(rules['new_vs_whole_data'].sum())} not found in whole-data rules)")
        for rr in top.itertuples(index=False):
            tag = "  [NEW]" if rr.new_vs_whole_data else ""
            lines.append(f"    {rr.antecedent} -> lift {rr.lift:.2f}, conf {rr.confidence:.1%}, n = {rr.count_X}{tag}")
        lines.append("")
    if all_rows:
        out = pd.concat(all_rows)
        save_table(out[["cluster", "cluster_n", "cluster_target_rate"] + OUT_COLS +
                       ["new_vs_whole_data", "lift_in_whole_data"]].round(5),
                   out_dir / "rules_per_cluster.csv")
    return lines


def _plot_top_rules(top: pd.DataFrame, tname, path):
    t = top.iloc[::-1]
    labels = [a if len(a) <= 90 else a[:87] + "..." for a in t["antecedent"]]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(t) + 1.3))
    ax.barh(range(len(t)), t["lift"], color=COLORS["series"][1], height=0.65)
    ax.set_yticks(range(len(t)), labels, fontsize=7.5)
    for i, (l, c, n) in enumerate(zip(t["lift"], t["confidence"], t["count_X"])):
        ax.text(l + 0.03, i, f"lift {l:.2f} · conf {c:.0%} · n={n}", va="center", fontsize=7, color=COLORS["muted"])
    ax.axvline(1, color=COLORS["text"], lw=1, ls="--")
    ax.set_xlabel("Lift (1 = no association)")
    ax.set_title(f"Top rules  ->  {tname}")
    ax.set_xlim(0, t["lift"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    save_fig(fig, path)
