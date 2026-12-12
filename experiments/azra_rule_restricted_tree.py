"""
azra_rule_restricted_tree.py - Kurallar agaca yeni bilgi mi katiyor, yoksa agaci sadelestiriyor mu?
=====================================================================================================
Split v2 (kaza bazli) development'inin 10 inner fold'unda, satir kolu (huseyin_tree_v2 ile ayni fold'lar,
ayni fold ici onisleme ve ayni metrikler). Holdout KULLANILMAZ.

Her fold'da, SADECE egitim kazalarindan:
  1. Kurallar cikarilir (huseyin_association_rules.mine_targets, kaza sayar, config.ASSOCIATION, hedef Serious).
  2. Tekrar filtresi: egitim kazalari 5 parcaya bolunur (StratifiedGroupKFold); her seferinde bir parca disarida
     kurallar yeniden cikarilir. Tam egitim verisinde bulunup en az 4/5 alt ornekte de bulunan kurallar tutulur.
  3. Bu kurallardan: kural alanlari F (kurallarda gecen degiskenler) ve "ayni kuralda birlikte gecme" grafi.

Kollar (her biri kendi aday izgarasi + ROC-AUC + 1-SE ile secilir):
  cart_full          : 23 degiskenin hepsi
  cart_rule_features : hepsi + en az 2 kosullu tekrar eden kurallar 0/1 sutun olarak (Irem'in kolu)
  cart_restricted    : sadece F
  cart_random        : |F| kadar rastgele degisken (N_RANDOM cekilis, metrikler cekilisler uzerinden ortalama)
  c45_full           : C4.5-style, kisitsiz
  c45_path           : C4.5-style, kokte sadece F; alt dugumlerde sadece yoldaki degiskenlerle ayni kuralda gecenler
CART izgarasi: Gini, tam agac + ccp_alpha (azra_final_selection.CCP). C4.5 izgarasi: pruning_cf (CFS), derinlik
siniri yok. 1-SE'de karmasiklik = fold modellerinin ortalama yaprak sayisi (kural kollari icin development'in
tamaminda ayrica kural cikarmamak icin).

Calistirma (proje klasorunden):
    python experiments/azra_rule_restricted_tree.py
    python experiments/azra_rule_restricted_tree.py --folds 0 1 --run-name azra_rule_restricted_smoke  # hizli
Ciktilar:
    outputs/<run-name>/  fold_rules.csv, cv_scores.csv, cv_summary.csv, selection.json, paired.csv,
                         stability.csv, experiment_config.json
    experiments/results/<run-name>.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import ece_evaluation as E  # noqa: E402
import huseyin_association_rules as H  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
from azra_final_selection import CCP, CFS, _num  # noqa: E402
from src.classification import resample  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402
from src.trees import C45Model, make_model  # noqa: E402
from src.utils import select_features  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
TARGET = "target=Serious"
REPL_SPLITS, REPL_MIN, N_RANDOM = 5, 4, 5
ARMS = ["cart_full", "cart_rule_features", "cart_restricted", "cart_random", "c45_full", "c45_path"]
ARM_TR = {"cart_full": "CART, tüm değişkenler", "cart_rule_features": "CART + kural değişkenleri (0/1)",
          "cart_restricted": "CART, sadece kural alanları", "cart_random": "CART, aynı sayıda rastgele alan",
          "c45_full": "C4.5, kısıtsız", "c45_path": "C4.5, yol kısıtlı"}
METRICS = ["row_roc_auc", "acc_roc_auc", "acc_recall_at_fpr20", "acc_recall_at_fpr30", "n_leaves"]
METRIC_TR = {"row_roc_auc": "ROC-AUC (satır)", "acc_roc_auc": "ROC-AUC (kaza)",
             "acc_recall_at_fpr20": "yakalama @ %20 yanlış alarm (kaza)",
             "acc_recall_at_fpr30": "yakalama @ %30 yanlış alarm (kaza)", "n_leaves": "yaprak sayısı"}


def cart_grid(values=CCP) -> dict:
    return {f"ccp_{_num(a)}": {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1,
                               "ccp_alpha": a} for a in values}


def c45_grid(values=CFS) -> dict:
    return {f"cf_{_num(cf)}": {"algorithm": "c45", "max_depth": None, "min_samples_leaf": 20, "min_gain_ratio": 0.01,
                               "pruning_cf": cf} for cf in values}


# -----------------------------------------------------------------------------
# Kurallar (sadece egitim satirlarindan)
# -----------------------------------------------------------------------------
def mine(raw_rows: pd.DataFrame, acc_ids: np.ndarray, settings: dict, assoc: dict) -> pd.DataFrame:
    """Verilen satirlardan kaza sayan Serious kurallari: rule_key, item_pairs, n_conditions, count_X, lift."""
    data = preprocess(raw_rows, settings["TARGET_COLUMN"], settings["TARGET_MODE"], settings["TARGET_MAPPING"],
                      settings["PREPROCESSING"])
    if len(data.df) != len(raw_rows):
        raise ValueError("Onisleme satir sayisini degistirdi.")
    feats = select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
    rules = H.mine_targets(data.df.reset_index(drop=True), feats, assoc, np.asarray(acc_ids))[TARGET]["rules"]
    cols = ["rule_key", "item_pairs", "n_conditions", "count_X", "lift"]
    return rules[cols].reset_index(drop=True) if len(rules) else pd.DataFrame(columns=cols)


def replicated_rules(raw_tr: pd.DataFrame, tr: pd.DataFrame, settings: dict, assoc: dict,
                     n_splits: int = REPL_SPLITS, min_count: int = REPL_MIN, seed: int = 42) -> pd.DataFrame:
    """Tam egitim kurallari + her kuralin kac alt ornekte (bir parca disarida) yeniden bulundugu.
    'kept' = alt orneklerin en az min_count'unda bulundu."""
    acc = tr.accident_id.to_numpy()
    full = mine(raw_tr, acc, settings, assoc)
    counts = Counter()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for keep, _ in sgkf.split(np.zeros(len(tr)), tr.target.to_numpy(), groups=acc):
        keep = np.sort(keep)   # kaza satirlari ardisik kalsin
        counts.update(set(mine(raw_tr.iloc[keep], acc[keep], settings, assoc).rule_key))
    full["replication"] = full.rule_key.map(counts).fillna(0).astype(int)
    full["kept"] = full.replication >= min_count
    return full


def rule_fields(rules: pd.DataFrame) -> list[str]:
    return sorted({f for pairs in rules.item_pairs for f, _ in pairs})


def cooccurrence_graph(rules: pd.DataFrame) -> dict[str, set[str]]:
    """Ayni kuralda birlikte gecen degiskenler birbirinin komsusu."""
    graph: dict[str, set[str]] = {}
    for pairs in rules.item_pairs:
        fields = sorted({f for f, _ in pairs})
        for f in fields:
            graph.setdefault(f, set())
        for a, b in combinations(fields, 2):
            graph[a].add(b)
            graph[b].add(a)
    return graph


def rule_columns(X: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Satir x kural 0/1 sutunlari ("1"/"0", agac kategorik bekliyor): satir kuralin butun kosullarini tasiyor mu."""
    out = {}
    for j, pairs in enumerate(rules.item_pairs):
        hit = np.ones(len(X), dtype=bool)
        for f, v in pairs:
            hit &= (X[f].astype(str) == v).to_numpy()
        out[f"RULE_{j + 1:02d}"] = np.where(hit, "1", "0")
    return pd.DataFrame(out, index=X.index)


def random_fields(features: list[str], k: int, n_draws: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(features, size=k, replace=False).tolist()) for _ in range(n_draws)]


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def fit_score(Xtr, ytr, Xva, spec, settings, roots=None, graph=None):
    """huseyin_tree_v2.fit_predict ile ayni (class_weight / resample), C4.5 icin istege bagli yol kisiti."""
    cfg = settings["CLASSIFICATION"]
    method = cfg["imbalance_method"]
    Xfit, yfit = resample(Xtr.reset_index(drop=True), pd.Series(np.asarray(ytr)), method,
                          cfg.get("sampling_ratio", 1.0), np.random.default_rng(settings["RANDOM_STATE"]))
    cw = cfg.get("class_weight", "balanced") if method == "class_weight" else None
    if spec["algorithm"] == "c45":
        model = C45Model(max_depth=spec.get("max_depth"), min_samples_leaf=spec.get("min_samples_leaf", 20),
                         min_gain_ratio=spec.get("min_gain_ratio", 0.01), class_weight=cw,
                         pruning_cf=spec.get("pruning_cf"), allowed_roots=roots, feature_graph=graph)
    else:
        model = make_model(spec, class_weight=cw, random_state=settings["RANDOM_STATE"])
    model.fit(Xfit, yfit)
    p = model.predict_proba(Xva)
    return model, p[:, list(model.classes_).index("Serious")]


def used_fields(model) -> set[str]:
    imp = model.feature_importance()
    return {f.split("=", 1)[0] for f in imp[imp > 0].index}


# -----------------------------------------------------------------------------
# Fold
# -----------------------------------------------------------------------------
def run_fold(raw, dev, fold, settings, assoc, grids, n_splits=REPL_SPLITS, min_count=REPL_MIN, n_random=N_RANDOM):
    t0 = time.time()
    tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
    rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
    prep = E.FoldPreprocessor(settings).fit(rtr)               # sadece egitim satirlari
    Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
    ytr, yva, acc_va = tr.target.to_numpy(), va.target.to_numpy(), va.accident_id.to_numpy()

    rules = replicated_rules(rtr, tr, settings, assoc, n_splits, min_count, settings["RANDOM_STATE"] + int(fold))
    kept = rules[rules.kept].reset_index(drop=True)
    F = [f for f in rule_fields(kept) if f in Xtr] or list(Xtr)       # kural yoksa kisit yok
    graph = cooccurrence_graph(kept)
    multi = kept[kept.n_conditions >= 2].reset_index(drop=True)
    Rtr, Rva = rule_columns(Xtr, multi), rule_columns(Xva, multi)
    draws = random_fields(list(Xtr), len(F), n_random, settings["RANDOM_STATE"] * 1000 + int(fold))

    designs = {   # kol -> [(egitim X, dogrulama X, kok kisiti, graf)] (cart_random: n_random cekilis)
        "cart_full": [(Xtr, Xva, None, None)],
        "cart_rule_features": [(pd.concat([Xtr, Rtr], axis=1), pd.concat([Xva, Rva], axis=1), None, None)],
        "cart_restricted": [(Xtr[F], Xva[F], None, None)],
        "cart_random": [(Xtr[d], Xva[d], None, None) for d in draws],
        "c45_full": [(Xtr, Xva, None, None)],
        "c45_path": [(Xtr, Xva, F, graph)],
    }
    rows, structure = [], []
    for arm, variants in designs.items():
        grid = grids["c45" if arm.startswith("c45") else "cart"]
        for name, spec in grid.items():
            per = []
            for a, b, roots, g in variants:
                model, score = fit_score(a, ytr, b, spec, settings, roots, g)
                m = T.both_units("row", yva, acc_va, score, settings)
                m.update(n_leaves=model.n_leaves, depth=model.depth, n_fields=a.shape[1])
                per.append(m)
                structure.append({"arm": arm, "candidate": name, "fold": int(fold),
                                  "used_fields": ";".join(sorted(used_fields(model)))})
            avg = pd.DataFrame(per).mean(numeric_only=True).to_dict()
            rows.append({"arm": arm, "candidate": name, "fold": int(fold), **avg})
    rules = rules.assign(fold=int(fold), item_pairs=rules.item_pairs.map(str))
    print(f"fold {int(fold) + 1}: {len(kept)}/{len(rules)} kural tekrar filtresini gecti, |F| = {len(F)}, "
          f"{time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows), rules, pd.DataFrame(structure), {"fold": int(fold), "F": F, "n_multi": len(multi)}


# -----------------------------------------------------------------------------
# Secim ve karsilastirma
# -----------------------------------------------------------------------------
def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in scores if c not in ("arm", "candidate", "fold")]
    s = scores.groupby(["arm", "candidate"])[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s


def one_se(summary_arm: pd.DataFrame, key: str, k: int) -> tuple[str, str, float]:
    """(en iyi, 1-SE secimi, esik). Karmasiklik = ortalama fold yaprak sayisi."""
    best = summary_arm[f"{key}_mean"].idxmax()
    thr = summary_arm.loc[best, f"{key}_mean"] - summary_arm.loc[best, f"{key}_std"] / np.sqrt(k)
    inside = summary_arm[summary_arm[f"{key}_mean"] >= thr - 1e-12]
    return best, inside["n_leaves_mean"].idxmin(), float(thr)


def paired(scores, sel, a, b, metrics=METRICS) -> list[dict]:
    """Ayni fold'larda b - a (secilen adaylarla). Ortalama fark, standart hata, b'nin daha iyi oldugu fold sayisi."""
    A = scores[(scores.arm == a) & (scores.candidate == sel[a])].set_index("fold")
    B = scores[(scores.arm == b) & (scores.candidate == sel[b])].set_index("fold").loc[A.index]
    out = []
    for m in metrics:
        d = (B[m] - A[m]).to_numpy()
        better = int((d < 0).sum()) if m == "n_leaves" else int((d > 0).sum())
        out.append({"comparison": f"{b} - {a}", "metric": m, "mean_a": A[m].mean(), "mean_b": B[m].mean(),
                    "diff": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                    "b_better_folds": better, "ties": int((np.abs(d) < 1e-9).sum()), "folds": len(d)})
    return out


def stability(structure: pd.DataFrame, sel: dict) -> pd.DataFrame:
    """Secilen modelin kullandigi alanlarin fold'lar arasi tutarliligi: ortalama ikili Jaccard."""
    rows = []
    for arm, cand in sel.items():
        s = structure[(structure.arm == arm) & (structure.candidate == cand)]
        sets = [set(x.split(";")) - {""} for x in s.used_fields]
        jac = [len(p & q) / len(p | q) if p | q else 1.0 for p, q in combinations(sets, 2)]
        counts = Counter(f for x in sets for f in x)
        rows.append({"arm": arm, "candidate": cand, "mean_pairwise_jaccard": float(np.mean(jac)) if jac else np.nan,
                     "distinct_fields_used": len(counts),
                     "fields_by_frequency": ", ".join(f"{f} ({n})" for f, n in counts.most_common())})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Rapor
# -----------------------------------------------------------------------------
def fmt(x, nd=3):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def write_report(path, run_name, summary, sel, best, thr, pairs, stab, fold_rules, fold_info, k, cfg):
    s = summary
    lines = [f"# Kural kısıtlı ağaç: kurallar ağaca bilgi mi katıyor, ağacı sadeleştiriyor mu? ({run_name})", "",
             f"Split v2 development, satır kolu, {k} inner fold (kazalar bölünmeden). Holdout kullanılmadı. "
             "Kurallar her fold'da sadece eğitim kazalarından çıkarıldı ve "
             f"{cfg['repl_splits']} alt örneğin en az {cfg['repl_min']}'ünde tekrar bulunanlar tutuldu. "
             "Her kol kendi ızgarasından ROC-AUC (satır) + 1-SE ile seçildi.", "",
             "## 1. Fold kuralları", ""]
    kept = fold_rules[fold_rules.kept]
    lines += [f"- Fold başına kural: ortalama {fold_rules.groupby('fold').size().mean():.1f}; tekrar filtresini geçen "
              f"ortalama {kept.groupby('fold').size().mean():.1f}.",
              f"- Kural alanı sayısı |F|: ortalama {np.mean([len(f['F']) for f in fold_info]):.1f} "
              f"(en az {min(len(f['F']) for f in fold_info)}, en çok {max(len(f['F']) for f in fold_info)}); "
              f"23 değişkenden.", ""]
    field_counts = Counter(f for fi in fold_info for f in fi["F"])
    lines += ["| Kural alanı | Kaç fold'da F'de |", "|---|---|"]
    lines += [f"| {f} | {n}/{k} |" for f, n in field_counts.most_common()]
    lines += ["", "## 2. Seçilen modeller", "",
              "| Kol | Seçilen (1-SE) | ROC-AUC satır | ROC-AUC kaza | Yakalama @ %30 yanlış alarm (kaza) "
              "| Ort. yaprak | Ort. alan |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        if arm not in sel:
            continue
        r = s.loc[(arm, sel[arm])]
        lines.append(f"| {ARM_TR[arm]} | `{sel[arm]}` | {fmt(r.row_roc_auc_mean)} ± {fmt(r.row_roc_auc_std)} | "
                     f"{fmt(r.acc_roc_auc_mean)} ± {fmt(r.acc_roc_auc_std)} | {fmt(r.acc_recall_at_fpr30_mean)} | "
                     f"{fmt(r.n_leaves_mean, 1)} | {fmt(r.n_fields_mean, 1)} |")
    lines += ["", "Ortalama ± std (10 fold). Std, fold'lar arası kararlılığın ölçüsü.", "",
              "## 3. Eşleştirilmiş karşılaştırmalar (aynı fold'lar, seçilen adaylar)", "",
              "Fark = ikinci kol − birinci kol. Fark iki standart hatadan küçükse kollar ayırt edilemiyor. "
              "Yaprak sayısında 'daha iyi' = daha az yaprak.", "",
              "| Karşılaştırma | Metrik | Birinci | İkinci | Fark ± SH | İkincinin daha iyi olduğu fold |",
              "|---|---|---|---|---|---|"]
    for p in pairs.itertuples(index=False):
        star = " *" if not pd.isna(p.se) and abs(p.diff) > 2 * p.se and p.se > 0 else ""
        lines.append(f"| {p.comparison} | {METRIC_TR[p.metric]} | {fmt(p.mean_a)} | {fmt(p.mean_b)} | "
                     f"{p.diff:+.4f} ± {fmt(p.se, 4)}{star} | {p.b_better_folds}/{p.folds} ({p.ties} eşit) |")
    lines += ["", "`*` = fark iki standart hatadan büyük.", "",
              "## 4. Ağaç yapısının kararlılığı", "",
              "Seçilen modelin her fold'da kullandığı alanlar; ortalama ikili Jaccard benzerliği "
              "(1 = her fold'da aynı alanlar).", "",
              "| Kol | Jaccard | Kullanılan farklı alan | Alanlar (kaç fold'da) |", "|---|---|---|---|"]
    for r in stab.itertuples(index=False):
        lines.append(f"| {ARM_TR[r.arm]} | {fmt(r.mean_pairwise_jaccard, 2)} | {r.distinct_fields_used} | "
                     f"{r.fields_by_frequency} |")
    lines += ["", "## 5. Seçim ayrıntısı", "", "| Kol | En iyi aday | 1-SE eşiği | Seçilen |", "|---|---|---|---|"]
    lines += [f"| {ARM_TR[a]} | `{best[a]}` | {thr[a]:.4f} | `{sel[a]}` |" for a in ARMS if a in sel]
    lines += ["", "## Yeniden üretme", "", "```", f"python experiments/azra_rule_restricted_tree.py --run-name {run_name}",
              "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(run_name, folds=None, repl_splits=REPL_SPLITS, repl_min=REPL_MIN, n_random=N_RANDOM, grids=None,
         overwrite=False, results_dir=RESULTS):
    out = ROOT / "outputs" / run_name
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} zaten var; yeni bir --run-name verin ya da --overwrite.")
    settings = E.load_settings()
    raw, dev = T.load_development(settings)
    assoc = H.association_settings({"targets": [("target", "Serious")]})
    grids = grids or {"cart": cart_grid(), "c45": c45_grid()}
    folds = sorted(dev.inner_fold.unique()) if folds is None else list(folds)
    parts = [run_fold(raw, dev, f, settings, assoc, grids, repl_splits, repl_min, n_random) for f in folds]
    scores = pd.concat([p[0] for p in parts], ignore_index=True)
    fold_rules = pd.concat([p[1] for p in parts], ignore_index=True)
    structure = pd.concat([p[2] for p in parts], ignore_index=True)
    fold_info = [p[3] for p in parts]
    summary = summarize(scores)
    k = len(folds)
    sel, best, thr = {}, {}, {}
    for arm in ARMS:
        b, c, t = one_se(summary.loc[arm], "row_roc_auc", k)
        best[arm], sel[arm], thr[arm] = b, c, t
    pairs = pd.DataFrame(sum([paired(scores, sel, "cart_full", b)
                              for b in ("cart_rule_features", "cart_restricted", "cart_random")], []) +
                         paired(scores, sel, "cart_random", "cart_restricted") +
                         paired(scores, sel, "c45_full", "c45_path"))
    stab = stability(structure, sel)
    out.mkdir(parents=True, exist_ok=True)
    fold_rules.to_csv(out / "fold_rules.csv", index=False)
    scores.round(5).to_csv(out / "cv_scores.csv", index=False)
    summary.round(5).to_csv(out / "cv_summary.csv")
    pairs.round(5).to_csv(out / "paired.csv", index=False)
    stab.to_csv(out / "stability.csv", index=False)
    structure.to_csv(out / "structure.csv", index=False)
    cfg = {"run_name": run_name, "folds": [int(f) for f in folds], "repl_splits": repl_splits, "repl_min": repl_min,
           "n_random": n_random, "grids": grids, "selection": "row_roc_auc + 1-SE (complexity = mean fold leaves)",
           "split": str(T.SPLIT.relative_to(ROOT)), "holdout": "not used"}
    (out / "selection.json").write_text(json.dumps({"best": best, "selected": sel, "one_se_threshold": thr,
                                                    "fold_F": fold_info}, indent=2, default=str), encoding="utf-8")
    (out / "experiment_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    results_dir.mkdir(parents=True, exist_ok=True)
    write_report(results_dir / f"{run_name}.md", run_name, summary, sel, best, thr, pairs, stab, fold_rules,
                 fold_info, k, cfg)
    print("Saved:", out)
    return {"scores": scores, "summary": summary, "selected": sel, "pairs": pairs, "stability": stab,
            "fold_rules": fold_rules, "fold_info": fold_info}


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="azra_rule_restricted_v1")
    ap.add_argument("--folds", type=int, nargs="+", help="Sadece bu inner fold'lar (hizli deneme icin)")
    ap.add_argument("--repl-splits", type=int, default=REPL_SPLITS)
    ap.add_argument("--repl-min", type=int, default=REPL_MIN)
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    main(a.run_name, a.folds, a.repl_splits, a.repl_min, a.n_random, overwrite=a.overwrite)
