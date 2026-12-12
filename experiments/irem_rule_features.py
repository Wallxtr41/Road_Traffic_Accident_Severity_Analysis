"""irem_rule_features.py - Association kurallari agaca 0/1 degisken olarak eklenince bir sey katiyor mu? (split v2)
=================================================================================================================
Soru (proje maddesi 3): birliktelik kurallari karar agacina bir sey katiyor mu?

Tasarim (Ece'nin onerisi):
  1. Her inner fold'da kurallar SADECE o fold'un egitim kazalarindan cikarilir (test fold'u kural cikarmaya girmez).
     Kural cikarma Huseyin'in kodu, degistirilmeden: huseyin_association_rules.mine_targets, kaza sayar
     (units = accident_id), config.ASSOCIATION ayarlari (MMS, lift >= 1.2, n(X) >= 30, Fisher + BH, improvement).
     Hedef: target=Serious. (Fatal kurallari fold basina 0-5 tane ve tekrar etmiyor; degisken yapilmadi.)
  2. Her kural bir 0/1 sutun olur ("1"/"0" metin, AccidentFeatures ile ayni bicim):
       - satir kolu (row)    : satir kuralin butun kosullarini tasiyor mu,
       - kaza kollari        : kazanin EN AZ BIR satiri kuralin butun kosullarini tasiyor mu (kural cikarmadaki
                               kaza tanimiyla ayni).
     Sutunlar egitim ve test satirlarina ayni kural listesiyle uygulanir; liste sadece egitimden gelir.
     Birincil kume: en az 2 kosullu kurallar. Tek kosullu kural ("A = v") agacin one-hot kodlamasindaki "A = v"
     sutununun birebir kopyasi oldugu icin yeni bilgi degil; tum kurallar (tek kosullular dahil) duyarlilik kolu.
  3. Agac (huseyin_tree_v2: ayni onisleme, ayni kollar, ayni fold'lar) bu sutunlarla ve onlarsiz egitilir.
       - Birincil: her kolun v2'de secilen adayi (experiments/huseyin_tree_v2_candidates.json) SABIT, iki hali
         ayni 10 fold'da: fark = kurallarla - kurallarsiz. Metrikler v2 ile ayni: kaza / satir ROC-AUC ve
         "ayni yanlis alarmda yakalama" (FPR %20 ve %30). Esikten bagimsiz oldugu icin esik secimi yanilgisi yok.
       - Ikincil: kurallarla 28 adaylik izgarada 1-SE ile yeniden secim (kural sutunlari agacin dogru
         karmasikligini degistirebilir). Kurallarsiz taraf v2'nin kendi CV skorlari.
  4. 4 grup tablosu (kaza duzeyi, 10 fold'un test kazalari birlesik): agac (kurallarsiz, esik 0,5) ciddi diyor mu x
     kazanin fold kurallarindan en az birine uyuyor mu.
  Kontrol: kurallarsiz kolun fold skorlari outputs/huseyin_tree_v2/<kol>/cv_scores.csv ile birebir ayni olmali
  (ayni veri, ayni fold, ayni model); degilse script durur.

Holdout kullanilmaz (sadece split dogrulamasi icin okunur, T.load_development).

Calistirma (proje klasorunden):
    python experiments/irem_rule_features.py                    # uc kol + izgara
    python experiments/irem_rule_features.py --no-grid          # sadece sabit aday karsilastirmasi (~1 dk)
    python experiments/irem_rule_features.py --features-only    # sadece 1. adim: fold kurallari ve 0/1 sutunlar
Ciktilar:
    outputs/irem_rule_features_v1/
        fold_rules.csv              her fold'un kurallari (egitimde ve test fold'unda kaza sayimlari, lift)
        fold_rule_summary.csv       fold basina kural sayisi, test fold'unda lift > 1 olan kural orani
        validation_rule_flags.csv   her development satiri, kendi test fold'unda: uydugu kural id'leri
        <kol>/cv_scores.csv         sabit aday, kurallarla / kurallarsiz, fold bazinda
        <kol>/rule_usage.csv        her fold'da agacin kullandigi kural sutunlari ve onem payi
        <kol>/grid_*.csv, selection_with_rules.json, rules_<aday>.csv (izgara acikken)
        paired_fixed.csv, paired_reselected.csv, four_groups.csv, experiment_config.json
    experiments/results/irem_rule_features_v1.md
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ece_evaluation as E  # noqa: E402
import experiments.huseyin_association_rules as H  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
from azra_final_selection import candidate_grid, one_se_choice  # noqa: E402
from src.classification import _rules_on_original  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402
from src.utils import select_features  # noqa: E402

RUN = "irem_rule_features_v1"
OUT = ROOT / "outputs" / RUN
REPORT = ROOT / "experiments" / "results" / f"{RUN}.md"
V2_OUT = ROOT / "outputs" / "huseyin_tree_v2"
TARGET = "target=Serious"
RULE_PREFIX = "RULE_"          # kural sutunlarinin adi: RULE_01, RULE_02, ... (fold icinde lift sirasina gore)
ARMS = T.ARMS
# Kural kumeleri. Birincil: en az 2 kosullu kurallar (etkilesimler). Tek kosullu bir kural ("A = v") agacin one-hot
# kodlamasinda zaten olan "A = v" sutununun (kaza kolunda "kazanin bir satirinda A = v" sutununun) BIREBIR kopyasi:
# agac icin yeni bilgi degil, sadece iki ozdes sutundan hangisinin secilecegini (yazi-tura) degistirir.
# "all" duyarlilik kolu: tek kosullular dahil butun kurallar (sadece sabit aday).
RULE_SETS = {"multi": "en az 2 koşullu kurallar", "all": "tüm kurallar (tek koşullular dahil)"}
PRIMARY = "multi"
PAIR_METRICS = ["acc_roc_auc", "row_roc_auc", "acc_recall_at_fpr20", "acc_recall_at_fpr30"]
METRIC_TR = {"acc_roc_auc": "ROC-AUC (kaza)", "row_roc_auc": "ROC-AUC (satır)",
             "acc_recall_at_fpr20": "yakalama @ %20 yanlış alarm (kaza)",
             "acc_recall_at_fpr30": "yakalama @ %30 yanlış alarm (kaza)"}


# -----------------------------------------------------------------------------
# 1. adim: fold ici kural cikarma ve 0/1 sutunlar
# -----------------------------------------------------------------------------
def association_settings() -> dict:
    """config.ASSOCIATION (Huseyin'in referans 'baseline' ayari), sadece Serious hedefi."""
    return H.association_settings({"targets": [("target", "Serious")]})


def mine_rules(raw_rows: pd.DataFrame, acc_ids: np.ndarray, settings: dict, assoc: dict) -> pd.DataFrame:
    """Verilen (egitim) satirlarindan kaza sayan Serious kurallari. Doner: lift sirasinda kurallar + rule_id.
    Onisleme FoldPreprocessor.fit ile ayni cagri (preprocess, sadece bu satirlar); item degerleri bu yuzden
    FoldPreprocessor.transform'un urettigi degerlerle ayni (fold_features bunu dogrular)."""
    acc_ids = np.asarray(acc_ids)
    if np.any(np.diff(acc_ids) < 0):
        raise ValueError("Kaza satirlari ardisik degil.")
    data = preprocess(raw_rows, settings["TARGET_COLUMN"], settings["TARGET_MODE"], settings["TARGET_MAPPING"],
                      settings["PREPROCESSING"])
    if len(data.df) != len(raw_rows):
        raise ValueError("Onisleme satir sayisini degistirdi.")
    feats = select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
    mined = H.mine_targets(data.df.reset_index(drop=True), feats, assoc, acc_ids)
    rules = mined[TARGET]["rules"]
    if not len(rules):
        return pd.DataFrame(columns=["rule_id", "rule_key", "antecedent", "item_pairs", "n_conditions",
                                     "train_count_X", "train_count_XT", "train_confidence", "train_lift",
                                     "train_p_adj_BH", "productive"])
    rules = rules.sort_values(["lift", "count_X"], ascending=[False, False]).reset_index(drop=True)
    width = max(2, len(str(len(rules))))
    return pd.DataFrame({
        "rule_id": [f"{RULE_PREFIX}{i + 1:0{width}d}" for i in range(len(rules))],
        "rule_key": rules["rule_key"], "antecedent": rules["antecedent"], "item_pairs": rules["item_pairs"],
        "n_conditions": rules["n_conditions"], "train_count_X": rules["count_X"],
        "train_count_XT": rules["count_XT"], "train_confidence": rules["confidence"], "train_lift": rules["lift"],
        "train_p_adj_BH": rules["p_adj_BH"], "productive": rules["productive"]})


def rule_mask(X: pd.DataFrame, rules: pd.DataFrame) -> np.ndarray:
    """Satir x kural bool matrisi: satir kuralin butun (ozellik = deger) kosullarini tasiyor mu."""
    M = np.zeros((len(X), len(rules)), dtype=bool)
    for j, items in enumerate(rules["item_pairs"]):
        m = np.ones(len(X), dtype=bool)
        for f, v in items:
            if f not in X:
                raise KeyError(f"Kural ozelligi onislenmis veride yok: {f}")
            m &= (X[f].astype(str) == v).to_numpy()
        M[:, j] = m
    return M


def accident_any(M: np.ndarray, acc_ids: np.ndarray) -> np.ndarray:
    """Satir duzeyi -> kaza duzeyi (kaza id sirasinda): kazanin en az bir satiri True mu."""
    acc_ids = np.asarray(acc_ids)
    starts = np.r_[0, np.flatnonzero(np.diff(acc_ids)) + 1]
    if not M.shape[1]:
        return np.zeros((len(starts), 0), dtype=bool)
    return np.maximum.reduceat(M.astype(np.int8), starts, axis=0) > 0


def as_columns(M: np.ndarray, rules: pd.DataFrame, index=None) -> pd.DataFrame:
    return pd.DataFrame(np.where(M, "1", "0"), columns=list(rules["rule_id"]), index=index)


def fold_features(raw, dev, fold, settings, assoc):
    """Bir fold icin: onisleme (FoldPreprocessor, egitimden), egitim kazalarindan kurallar, satir ve kaza
    duzeyi kural maskeleri. Doner: sozluk (huseyin_tree_v2.cross_validate ile ayni X'ler + kural maskeleri)."""
    tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
    rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
    prep = E.FoldPreprocessor(settings).fit(rtr)
    Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
    rules = mine_rules(rtr, tr.accident_id.to_numpy(), settings, assoc)
    Mtr, Mva = rule_mask(Xtr, rules), rule_mask(Xva, rules)
    return {"fold": int(fold), "tr": tr, "va": va, "Xtr": Xtr, "Xva": Xva, "rules": rules,
            "Mtr": Mtr, "Mva": Mva,
            "Atr": accident_any(Mtr, tr.accident_id.to_numpy()), "Ava": accident_any(Mva, va.accident_id.to_numpy())}


def rule_stats(ff) -> pd.DataFrame:
    """Kural tablosu + test fold'unda (kaza duzeyi) sayimlar. Test sayimlari SADECE bilgi icin; kural secimine
    ve agaca girmez."""
    r = ff["rules"].drop(columns=["item_pairs"]).copy()
    y_va = T.accident_target(ff["va"].target.to_numpy(), ff["va"].accident_id.to_numpy()).to_numpy() == "Serious"
    A = ff["Ava"]
    cX = A.sum(axis=0)
    cXT = (A & y_va[:, None]).sum(axis=0)
    r.insert(0, "fold", ff["fold"])
    r["test_count_X"] = cX
    r["test_count_XT"] = cXT
    r["test_confidence"] = np.divide(cXT, cX, out=np.full(len(cX), np.nan), where=cX > 0)
    r["test_lift"] = r["test_confidence"] / y_va.mean()
    return r


# -----------------------------------------------------------------------------
# 2. adim: agac, kurallarla / kurallarsiz
# -----------------------------------------------------------------------------
def rule_subset(rules: pd.DataFrame, rule_set) -> np.ndarray:
    """Kural kumesine giren kurallarin bool maskesi (rule_set None ise hicbiri)."""
    if rule_set is None:
        return np.zeros(len(rules), dtype=bool)
    if rule_set == "multi":
        return (rules["n_conditions"] >= 2).to_numpy()
    if rule_set == "all":
        return np.ones(len(rules), dtype=bool)
    raise ValueError(rule_set)


def arm_data(arm, ff, rule_set):
    """huseyin_tree_v2.cross_validate ile ayni X / y; rule_set verilirse o kumenin kural sutunlari eklenir."""
    tr, va = ff["tr"], ff["va"]
    sel = rule_subset(ff["rules"], rule_set)
    with_rules = bool(sel.any())
    rules = ff["rules"][sel]
    ytr, yva = tr.target.to_numpy(), va.target.to_numpy()
    if T.unit_of(arm) == "accident":
        feat = T.AccidentFeatures(drop_missing=arm == "accident_nomiss").fit(ff["Xtr"])
        Xtr, Xva = feat.transform(ff["Xtr"], tr.accident_id), feat.transform(ff["Xva"], va.accident_id)
        ytr_fit = T.accident_target(ytr, tr.accident_id.to_numpy()).to_numpy()
        if with_rules:
            Xtr = pd.concat([Xtr, as_columns(ff["Atr"][:, sel], rules, Xtr.index)], axis=1)
            Xva = pd.concat([Xva, as_columns(ff["Ava"][:, sel], rules, Xva.index)], axis=1)
    else:
        Xtr, Xva, ytr_fit = ff["Xtr"], ff["Xva"], ytr
        if with_rules:
            Xtr = pd.concat([Xtr, as_columns(ff["Mtr"][:, sel], rules)], axis=1)
            Xva = pd.concat([Xva, as_columns(ff["Mva"][:, sel], rules)], axis=1)
    return Xtr, ytr_fit, Xva, yva


def rule_importance(model) -> tuple[float, list[str]]:
    imp = model.feature_importance()
    r = imp[[c for c in imp.index if c.startswith(RULE_PREFIX)]]
    return float(r.sum()), list(r[r > 0].index)


def run_fold(arm, ff, specs, settings, rule_set):
    Xtr, ytr, Xva, yva = arm_data(arm, ff, rule_set)
    tag = rule_set or "none"
    n_cols = int(rule_subset(ff["rules"], rule_set).sum())
    rows, oof, usage = [], [], []
    for name, spec in specs.items():
        model, score, _ = T.fit_predict(Xtr, ytr, Xva, spec, settings)
        rows.append({"candidate": name, "fold": ff["fold"], "rules": tag, "n_rule_columns": n_cols, "n_leaves": model.n_leaves, "depth": model.depth,
                     **T.both_units(arm, yva, ff["va"].accident_id.to_numpy(), score, settings)})
        ids = ff["va"].row_id.to_numpy() if T.unit_of(arm) == "row" else np.unique(ff["va"].accident_id)
        oof.append(pd.DataFrame({"candidate": name, "fold": ff["fold"], "rules": tag, "id": ids,
                                 "p_serious": score}))
        if rule_set is not None:
            share, used = rule_importance(model)
            keys = ff["rules"].set_index("rule_id").loc[used, "rule_key"].tolist() if used else []
            usage.append({"candidate": name, "fold": ff["fold"], "rules": tag, "rule_importance_share": share,
                          "n_rule_columns_used": len(used), "rules_used": " | ".join(keys)})
    return rows, oof, usage


def summarize(scores):
    metric_cols = [c for c in scores if c not in ("candidate", "fold", "rules")]
    s = scores.groupby("candidate")[metric_cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, label_a, label_b, arm) -> list[dict]:
    """b - a, ayni fold'larda. a, b: fold indeksli metrik tablolari."""
    a, b = a.sort_index(), b.sort_index()
    if list(a.index) != list(b.index):
        raise ValueError("Fold'lar uyusmuyor.")
    out = []
    for m in PAIR_METRICS:
        d = (b[m] - a[m]).to_numpy()
        out.append({"arm": arm, "a": label_a, "b": label_b, "metric": m, "a_mean": a[m].mean(), "b_mean": b[m].mean(),
                    "mean_diff_b_minus_a": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
                    "b_wins": int((d > 1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum()), "folds": len(d)})
    return out


def check_against_v2(arm, base_scores, final):
    """Kurallarsiz sabit adayin fold skorlari v2'ninkiyle ayni olmali (ayni veri / fold / model)."""
    path = V2_OUT / arm / "cv_scores.csv"
    if not path.exists():
        return "v2 cv_scores.csv bulunamadı; kontrol atlandı"
    v2 = pd.read_csv(path)
    v2 = v2[v2.candidate == final].set_index("fold").sort_index()
    mine = base_scores.set_index("fold").sort_index()
    cols = [c for c in v2.columns if c in mine.columns and c != "candidate"]
    diff = (v2[cols] - mine[cols].astype(float)).abs().max().max()
    if diff > 1e-4:   # v2 cv_scores 5 basamaga yuvarlanmis
        raise AssertionError(f"[{arm}] kurallarsiz skorlar v2 ile uyusmuyor (en buyuk fark {diff:.2e}).")
    return f"v2 ile aynı (en büyük fark {diff:.1e}, {len(cols)} metrik × {len(v2)} fold)"


def full_dev_with_rules(arm, raw, dev, settings, assoc):
    """Development'in tamami: kurallar tum development kazalarindan, agac bu sutunlarla. Sadece izgarada 1-SE icin
    yaprak sayisi ve secilen agacin yorumu icin (CV skorlarina girmez)."""
    rdev = raw.iloc[dev.row_id]
    prep = E.FoldPreprocessor(settings).fit(rdev)
    X = prep.transform(rdev).reset_index(drop=True)
    rules = mine_rules(rdev, dev.accident_id.to_numpy(), settings, assoc)
    rules = rules[rule_subset(rules, PRIMARY)].reset_index(drop=True)
    M = rule_mask(X, rules)
    y = dev.target.to_numpy()
    if T.unit_of(arm) == "accident":
        feat = T.AccidentFeatures(drop_missing=arm == "accident_nomiss").fit(X)
        Xa = feat.transform(X, dev.accident_id)
        X = pd.concat([Xa, as_columns(accident_any(M, dev.accident_id.to_numpy()), rules, Xa.index)], axis=1)
        y = T.accident_target(y, dev.accident_id.to_numpy()).to_numpy()
    else:
        X = pd.concat([X, as_columns(M, rules)], axis=1)
    return X, y, rules


def four_groups(arm, folds_ff, base_oof, settings) -> pd.DataFrame:
    """Kaza duzeyi: agac (kurallarsiz sabit aday, esik decision_threshold) x kural (fold'un birincil kumedeki
    kurallarindan >= 1'ine uyuyor)."""
    thr = settings["CLASSIFICATION"]["decision_threshold"]
    parts = []
    for ff in folds_ff:
        va = ff["va"]
        acc = np.unique(va.accident_id)
        y = T.accident_target(va.target.to_numpy(), va.accident_id.to_numpy()).to_numpy() == "Serious"
        o = base_oof[base_oof.fold == ff["fold"]]
        if T.unit_of(arm) == "row":
            s_row = o.set_index("id").loc[va.row_id, "p_serious"].to_numpy()
            s_acc = pd.Series(s_row).groupby(va.accident_id.to_numpy(), sort=True).max().to_numpy()
        else:
            s_acc = o.set_index("id").loc[acc, "p_serious"].to_numpy()
        parts.append(pd.DataFrame({"fold": ff["fold"], "accident_id": acc, "serious": y,
                                   "tree": s_acc >= thr,
                                   "rule": ff["Ava"][:, rule_subset(ff["rules"], PRIMARY)].any(axis=1)}))
    d = pd.concat(parts, ignore_index=True)
    total_serious = int(d.serious.sum())
    rows = []
    for name, m in [("ikisi de ciddi diyor", d.tree & d.rule), ("sadece ağaç", d.tree & ~d.rule),
                    ("sadece kural", ~d.tree & d.rule), ("ikisi de demiyor", ~d.tree & ~d.rule)]:
        rows.append({"arm": arm, "group": name, "accidents": int(m.sum()), "serious": int(d.serious[m].sum()),
                     "serious_rate": d.serious[m].mean() if m.any() else np.nan,
                     "share_of_all_serious": d.serious[m].sum() / total_serious})
    rows.append({"arm": arm, "group": "toplam", "accidents": len(d), "serious": total_serious,
                 "serious_rate": d.serious.mean(), "share_of_all_serious": 1.0})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Rapor
# -----------------------------------------------------------------------------
def pooled_lift(rules: pd.DataFrame, ctx) -> float:
    """Test fold'larinda birlesik lift: toplam ciddi eslesme / toplam eslesme / development kaza taban orani."""
    return float(rules.test_count_XT.sum() / rules.test_count_X.sum() / ctx["acc_base_rate"])


def sig(p) -> bool:
    return p["se"] > 0 and abs(p["mean_diff_b_minus_a"]) >= 2 * p["se"]


def write_report(ctx):
    fr, fs, k = ctx["fold_rules"], ctx["fold_summary"], ctx["k"]
    multi = fr[fr.n_conditions >= 2]
    nsv = fr[~fr.rule_key.str.contains("Number_of_vehicles_involved=1", regex=False)]
    L = ["# Association kuralları ağaca 0/1 değişken olarak: katkı var mı? (split v2)", "",
         f"Split v2 development: {ctx['n_rows']:,} satır, {ctx['n_acc']:,} kaza. Holdout kullanılmadı. "
         f"CV: split v2'nin {k} inner fold'u (`huseyin_tree_v2` ile aynı fold'lar ve aynı önişleme).", "",
         "**Tasarım.** Her fold'da kurallar sadece o fold'un eğitim kazalarından çıkarıldı "
         "(`huseyin_association_rules.mine_targets`, kaza sayan hali, `config.ASSOCIATION` ayarları, hedef Serious). "
         "Her kural bir 0/1 sütun oldu: satır kolunda \"satır kuralın bütün koşullarını taşıyor mu\", kaza kollarında "
         "\"kazanın en az bir satırı taşıyor mu\". Ağaç bu sütunlarla ve onlarsız, aynı fold'larda eğitildi. "
         "Karşılaştırma eşikten bağımsız metriklerle (ROC-AUC ve aynı yanlış alarm oranında yakalama), yani eşik "
         "seçiminden gelen yanılgı yok.", "",
         "**Hangi kurallar sütun oldu.** Birincil analizde en az 2 koşullu kurallar (etkileşimler). Tek koşullu bir kural "
         "(ör. \"tek araç\") ağacın one-hot kodlamasında zaten olan sütunun birebir kopyası; ağaca yeni bilgi vermez, "
         "sadece iki özdeş sütundan hangisinin seçileceğini değiştirir ve \"ağaç kuralı kullandı\" sayımını şişirir. "
         "Tüm kurallarla (tek koşullular dahil) sonuç duyarlılık sütununda.", "",
         "## 1. Fold kuralları", "",
         f"Fold başına kural sayısı: ortalama {fs.n_rules.mean():.1f} (en az {fs.n_rules.min()}, en çok {fs.n_rules.max()}); "
         f"bunların ortalama {multi.groupby('fold').size().mean():.1f} tanesi en az 2 koşullu. "
         f"Toplam {fr.rule_key.nunique()} farklı kural; {int((fr.groupby('rule_key').fold.nunique() == k).sum())} "
         f"kural {k} fold'un hepsinde bulundu.", "",
         f"- Kuralların **{ctx['share_single']:.0%}**'i \"Number_of_vehicles_involved = 1\" (tek araç) koşulunu içeriyor; "
         f"\"tek araç\" tek başına da {int((fr.rule_key == 'Number_of_vehicles_involved=1').sum())}/{k} fold'da kural. "
         "Ağacın ilk ve en güçlü bölünmesi de bu. Yani kurallar çoğunlukla ağacın zaten kurduğu \"tek araç\" grubunun "
         "alt kırılımları.",
         f"- Test fold'unda (kural çıkarmaya girmeyen kazalar) lift > 1 olan kural oranı {ctx['share_test_lift_gt1']:.0%}; "
         f"medyan lift eğitimde {fr.train_lift.median():.2f}, testte {fr.test_lift.median():.2f}.",
         f"- \"Tek araç\" içermeyen kurallar ({len(nsv)} (fold, kural) çifti, {nsv.rule_key.nunique()} farklı kural) "
         f"test fold'unda tutmuyor: birleşik test lift'i {pooled_lift(nsv, ctx):.2f} "
         f"({int(nsv.test_count_X.sum())} eşleşmede {int(nsv.test_count_XT.sum())} ciddi), \"tek araç\" içerenlerde "
         f"{pooled_lift(fr.drop(nsv.index), ctx):.2f}. Bu kurallara test fold'unda uyan kaza sayısı küçük "
         f"(medyan {nsv.test_count_X.median():.0f}); tek tek değil, toplu olarak okunmalı. Birleşik sayımda örtüşen kurallar "
         "aynı kazayı birden çok kez sayabilir.", "",
         "En sık bulunan kurallar:", "", "| Kural | Bulunduğu fold | Medyan lift (eğitim → test) |", "|---|---|---|"]
    top = (fr.groupby("rule_key").agg(n=("fold", "nunique"), tl=("train_lift", "median"), vl=("test_lift", "median"))
           .sort_values(["n", "tl"], ascending=False).head(8))
    for r in top.itertuples():
        L.append(f"| {r.Index} | {r.n}/{k} | {r.tl:.2f} → {r.vl:.2f} |")
    if ctx.get("features_only"):
        L += ["", "Sadece 1. adım çalıştırıldı (`--features-only`)."]
        REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
        return
    L += ["", "## 2. Ağaç, kurallarla ve kurallarsız (v2'de seçilen aday sabit)", "",
          "Her kolun v2'de seçilen ağacı (aynı hiperparametreler), aynı 10 test fold'unda. "
          "Fark = kurallarla − kurallarsız (ortalama ± standart hata). `*` = fark iki standart hatadan büyük. "
          "Son sütun: tek koşullular dahil tüm kurallarla aynı fark.", ""]
    for arm in ctx["arms"]:
        a = ctx["arm"][arm]
        L += [f"### {arm} (`{a['final']}`)", "", f"Kontrol: kurallarsız skorlar {a['v2_check']}.", "",
              "| Metrik | Kurallarsız | ≥2 koşullu kurallarla | Fark ± SH | Kurallı halin daha iyi olduğu fold | "
              "Tüm kurallarla fark |", "|---|---|---|---|---|---|"]
        for p, q in zip(a["paired_fixed"][PRIMARY], a["paired_fixed"]["all"]):
            ties = f" ({p['ties']} eşit)" if p["ties"] else ""
            L.append(f"| {METRIC_TR[p['metric']]} | {p['a_mean']:.3f} | {p['b_mean']:.3f} | "
                     f"{p['mean_diff_b_minus_a']:+.4f} ± {p['se']:.4f}{' *' if sig(p) else ''} | "
                     f"{p['b_wins']}/{p['folds']}{ties} | {q['mean_diff_b_minus_a']:+.4f}{' *' if sig(q) else ''} |")
        u = a["usage_fixed"][PRIMARY]
        L += ["", f"≥2 koşullu kural sütunlarını ağaç {int((u.n_rule_columns_used > 0).sum())}/{len(u)} fold'da kullandı "
              f"(ortalama önem payı {u.rule_importance_share.mean():.0%}). Ortalama yaprak: kurallarsız "
              f"{a['leaves_base']:.1f}, kurallarla {a['leaves_rules'][PRIMARY]:.1f}."]
        used = u.rules_used[u.rules_used != ""].str.split(r" \| ").explode().value_counts()
        if len(used):
            L += ["", "Kullanılan kural sütunları: " + "; ".join(f"{kk} ({v} fold)" for kk, v in used.head(4).items())]
        L.append("")
    if ctx.get("grid"):
        L += ["## 3. Kurallarla yeniden seçim (28 aday, 1-SE)", "",
              "Kural sütunları ağacın doğru karmaşıklığını değiştirebileceği için ≥2 koşullu kurallı veride Azra'nın "
              "ızgarası ve 1-SE kuralı yeniden uygulandı. Kurallarsız taraf v2'nin seçtiği model.", "",
              "| Kol | v2 seçimi (kurallarsız) | Kurallarla seçilen | Yaprak (tüm development) | Ağaç kural kullanıyor mu (tüm development) |",
              "|---|---|---|---|---|"]
        for arm in ctx["arms"]:
            g = ctx["arm"][arm]["grid"]
            L.append(f"| {arm} | `{ctx['arm'][arm]['final']}` | `{g['final']}` | {g['n_leaves']} | {g['uses_rules']} |")
        L += ["", "| Kol | Metrik | v2 seçimi | Kurallarla seçilen | Fark ± SH | Kurallı seçimin daha iyi olduğu fold |",
              "|---|---|---|---|---|---|"]
        for arm in ctx["arms"]:
            for p in ctx["arm"][arm]["grid"]["paired"]:
                ties = f" ({p['ties']} eşit)" if p["ties"] else ""
                L.append(f"| {arm} | {METRIC_TR[p['metric']]} | {p['a_mean']:.3f} | {p['b_mean']:.3f} | "
                         f"{p['mean_diff_b_minus_a']:+.4f} ± {p['se']:.4f}{' *' if sig(p) else ''} | "
                         f"{p['b_wins']}/{p['folds']}{ties} |")
        L.append("")
        for arm in ctx["arms"]:
            g = ctx["arm"][arm]["grid"]
            if g["rules_text"]:
                L += [f"`{arm}`, kurallarla seçilen ağacın en riskli yaprakları (tüm development, destek ≥ 30):", "", "```"]
                L += g["rules_text"] + ["```", ""]
    fg = ctx["four_groups"]
    L += ["## 4. Ağaç ve kurallar aynı kazaları mı yakalıyor? (4 grup)", "",
          f"10 fold'un test kazaları birleşik ({ctx['n_acc']:,} kaza). Ağaç: kurallarsız sabit aday, eşik "
          f"{ctx['threshold']} (class_weight=balanced). Kural: kaza, kendi fold'unun ≥2 koşullu kurallarından en az "
          "birine uyuyor.", ""]
    for arm in ctx["arms"]:
        L += [f"**{arm}**", "", "| Grup | Kaza | Ciddi | Ciddi oranı | Tüm ciddilerin payı |", "|---|---|---|---|---|"]
        for r in fg[fg.arm == arm].itertuples():
            rate = "—" if pd.isna(r.serious_rate) else f"{r.serious_rate:.1%}"
            L.append(f"| {r.group} | {r.accidents:,} | {r.serious:,} | {rate} | {r.share_of_all_serious:.0%} |")
        L.append("")
    L += ["## Sonuç", ""] + ctx["conclusion"] + ["", "## Notlar", "",
          "- Kural ayarları Hüseyin'in referans ayarı (`config.ASSOCIATION`, MMS). Kurallar her fold'da yeniden "
          "çıkarıldığı için fold'dan fold'a liste değişiyor; sütun adları (`RULE_01`...) fold içinde lift sırası, "
          "fold'lar arasında aynı ad aynı kural demek değil (`fold_rules.csv`'de `rule_key`).",
          "- \"@ %X yanlış alarm\" v2'deki gibi ROC noktaları arasında doğrusal ara değer; iki hal aynı yanlış alarm "
          "oranında karşılaştırılıyor.",
          "- Fatal kuralları fold başına 0–5 tane ve fold'lar arasında tekrar etmiyor (Hüseyin'in v2 raporu); bu yüzden "
          "değişken yapılmadı.", "- Holdout açılmadı.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def conclusion(ctx) -> list[str]:
    out, any_sig = [], False
    for arm in ctx["arms"]:
        pf = {x["metric"]: x for x in ctx["arm"][arm]["paired_fixed"][PRIMARY]}
        p, q = pf["acc_roc_auc"], pf["acc_recall_at_fpr30"]
        any_sig |= sig(p) or sig(q)
        out.append(f"- **{arm}:** ≥2 koşullu kurallar eklenince kaza ROC-AUC {p['mean_diff_b_minus_a']:+.4f} ± {p['se']:.4f} "
                   f"({p['b_wins']}/{p['folds']} fold'da daha iyi), %30 yanlış alarmda yakalama "
                   f"{q['mean_diff_b_minus_a'] * 100:+.1f} puan. " +
                   ("Fark iki standart hatadan büyük." if sig(p) else "Fark iki standart hatanın içinde: ayırt edilemiyor."))
        if ctx.get("grid"):
            g = {x["metric"]: x for x in ctx["arm"][arm]["grid"]["paired"]}["acc_roc_auc"]
            any_sig |= sig(g)
            out.append(f"  Kurallarla yeniden seçimde (`{ctx['arm'][arm]['grid']['final']}`) kaza ROC-AUC farkı "
                       f"{g['mean_diff_b_minus_a']:+.4f} ± {g['se']:.4f}.")
    if not any_sig:
        out += ["", "Kurallar ağaca ölçülebilir bir katkı sağlamıyor. Neden: kuralların büyük çoğunluğu \"tek araç\" "
                "koşulunu içeriyor, yani ağacın zaten ilk bölünmesiyle yakaladığı grubun içinde; \"tek araç\" dışındaki "
                "kurallar ise test fold'larında tekrar etmiyor. Raporlanacak bulgu: iki yöntem aynı ana risk faktörünü "
                "(tek araçlı kaza) buluyor; kuralların eklediği alt kırılımlar ağacın sıralamasını değiştirmiyor."]
    return out


# -----------------------------------------------------------------------------
def main(arms, grid, features_only, overwrite):
    if (OUT.exists() or REPORT.exists()) and not overwrite:
        raise FileExistsError(f"{OUT} ya da {REPORT} zaten var. --overwrite ile kendi ciktini yeniden yaz.")
    t0 = time.time()
    settings = E.load_settings()
    raw, dev = T.load_development(settings)
    assoc = association_settings()
    k = dev.inner_fold.nunique()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # --- 1. adim ---
    folds_ff = []
    for fold in sorted(dev.inner_fold.unique()):
        t1 = time.time()
        ff = fold_features(raw, dev, fold, settings, assoc)
        folds_ff.append(ff)
        print(f"fold {fold + 1}/{k}: {len(ff['rules'])} kural, {time.time() - t1:.0f} s", flush=True)
    fold_rules = pd.concat([rule_stats(ff) for ff in folds_ff], ignore_index=True)
    fold_summary = fold_rules.groupby("fold").agg(
        n_rules=("rule_id", "size"), median_train_lift=("train_lift", "median"),
        median_test_lift=("test_lift", "median"),
        share_test_lift_gt1=("test_lift", lambda s: float((s > 1).mean()))).reset_index()
    H.save_csv(fold_rules, OUT / "fold_rules.csv")
    H.save_csv(fold_summary, OUT / "fold_rule_summary.csv")
    flags = []
    for ff in folds_ff:
        ids = np.asarray(ff["rules"]["rule_id"])
        flags.append(pd.DataFrame({
            "row_id": ff["va"].row_id.to_numpy(), "accident_id": ff["va"].accident_id.to_numpy(), "fold": ff["fold"],
            "n_rules_matched_row": ff["Mva"].sum(axis=1),
            "rules_matched_row": [" ".join(ids[m]) for m in ff["Mva"]]}))
    H.save_csv(pd.concat(flags, ignore_index=True).sort_values("row_id"), OUT / "validation_rule_flags.csv")
    ctx = {"n_rows": len(dev), "n_acc": int(dev.accident_id.nunique()), "k": k, "fold_rules": fold_rules,
           "fold_summary": fold_summary, "arms": list(arms),
           "acc_base_rate": float(T.accident_target(dev.target.to_numpy(), dev.accident_id.to_numpy()).eq("Serious").mean()),
           "share_single": float(fold_rules.rule_key.str.contains("Number_of_vehicles_involved=1").mean()),
           "share_test_lift_gt1": float((fold_rules.test_lift > 1).mean()),
           "threshold": settings["CLASSIFICATION"]["decision_threshold"], "features_only": features_only,
           "grid": grid and not features_only, "arm": {}}
    if features_only:
        write_report(ctx)
        print("Yazildi:", OUT, REPORT)
        return

    # --- 2. adim ---
    cand = json.loads(T.CAND_JSON.read_text(encoding="utf-8"))
    all_specs, meta = candidate_grid()
    paired_fixed, paired_resel, fg_all = [], [], []
    for arm in arms:
        out = OUT / arm
        out.mkdir()
        (final, spec), = cand[arm].items()
        if all_specs.get(final) != spec:
            raise ValueError(f"[{arm}] v2 adayi izgaradakiyle ayni degil: {final}")
        rows, oofs, usages = [], [], []
        for ff in folds_ff:
            for rule_set in (None, *RULE_SETS):
                specs = all_specs if (grid and rule_set == PRIMARY) else {final: spec}
                r, o, u = run_fold(arm, ff, specs, settings, rule_set)
                rows += r; oofs += o; usages += u
            print(f"[{arm}] fold {ff['fold'] + 1}/{k}", flush=True)
        scores, oof, usage = pd.DataFrame(rows), pd.concat(oofs, ignore_index=True), pd.DataFrame(usages)
        fixed = scores[scores.candidate == final]
        base = fixed[fixed.rules == "none"]
        v2_check = check_against_v2(arm, base, final)
        pf = {rs: paired_diff(base.set_index("fold"), fixed[fixed.rules == rs].set_index("fold"),
                              "kurallarsiz", f"kurallarla ({rs})", arm) for rs in RULE_SETS}
        for rs in RULE_SETS:
            paired_fixed += [{**p, "rule_set": rs} for p in pf[rs]]
        H.save_csv(fixed.round(6), out / "cv_scores.csv")
        H.save_csv(oof[oof.candidate == final], out / "oof_predictions.csv")
        H.save_csv(usage, out / "rule_usage.csv")
        a = {"final": final, "v2_check": v2_check, "paired_fixed": pf,
             "usage_fixed": {rs: usage[(usage.candidate == final) & (usage.rules == rs)] for rs in RULE_SETS},
             "leaves_base": base.n_leaves.mean(),
             "leaves_rules": {rs: fixed[fixed.rules == rs].n_leaves.mean() for rs in RULE_SETS}}
        fg_all.append(four_groups(arm, folds_ff, oof[(oof.candidate == final) & (oof.rules == "none")], settings))
        if grid:
            g_scores = scores[scores.rules == PRIMARY]
            summ = summarize(g_scores)
            X, y, rules_full = full_dev_with_rules(arm, raw, dev, settings, assoc)
            models = {n: T.fit_predict(X, y, X, s, settings) for n, s in all_specs.items()}
            summ["n_leaves"] = [models[c][0].n_leaves for c in summ.index]
            summ["depth"] = [models[c][0].depth for c in summ.index]
            summ["family"] = [meta[c][0] for c in summ.index]
            key = "row_roc_auc" if T.unit_of(arm) == "row" else "acc_roc_auc"
            best, gfinal = one_se_choice(summ, key, k)
            model, _, cols = models[gfinal]
            share, used = rule_importance(model)
            tr_rules = _rules_on_original(model, X[cols].reset_index(drop=True), pd.Series(y), "Serious")
            tr_rules["lift_vs_overall"] = tr_rules["Serious_rate"] / (y == "Serious").mean()
            tr_rules = tr_rules.sort_values(["Serious_rate", "support_n"], ascending=False)
            id2key = dict(zip(rules_full.rule_id, rules_full.rule_key))

            def readable(rule):
                for rid in sorted(id2key, key=len, reverse=True):
                    rule = rule.replace(rid, f"[kural: {id2key[rid]}]")
                return T.readable_rule(rule) if T.unit_of(arm) == "accident" else rule
            tr_rules["rule_readable"] = tr_rules["rule"].map(readable)
            text = [f"{i}. IF {x['rule_readable']}\n   THEN ciddi oranı = {x['Serious_rate']:.1%} (n = {x['support_n']}, "
                    f"lift = {x['lift_vs_overall']:.2f})"
                    for i, x in enumerate(tr_rules[tr_rules.support_n >= 30].head(5).to_dict("records"), 1)]
            # kurallarsiz taraf: v2'nin secimi, bu kosuda yeniden hesaplanan (v2 ile ayni oldugu yukarida dogrulandi;
            # v2'nin CSV'si 5 basamaga yuvarlandigi icin yuvarlama farklari "kazanma" sayilmasin diye o kullanilmaz)
            gs = g_scores[g_scores.candidate == gfinal].set_index("fold")
            pr = paired_diff(base.set_index("fold"), gs, f"v2:{final}", f"kurallarla:{gfinal}", arm)
            paired_resel += pr
            summ.sort_values(f"{key}_mean", ascending=False).round(5).to_csv(out / "grid_cv_summary.csv")
            H.save_csv(g_scores.round(6), out / "grid_cv_scores.csv")
            H.save_csv(tr_rules.round(4), out / f"rules_{gfinal}.csv")
            H.save_csv(rules_full.drop(columns=["item_pairs"]), out / "full_development_rules.csv")
            sel = {"arm": arm, "selection_metric": key, "best_by_metric": best, "final": gfinal,
                   "final_spec": all_specs[gfinal], "n_leaves_full_dev": model.n_leaves,
                   "rule_importance_share_full_dev": share, "rule_columns_used_full_dev":
                   [id2key[u] for u in used]}
            (out / "selection_with_rules.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False, default=str),
                                                          encoding="utf-8")
            a["grid"] = {"final": gfinal, "n_leaves": model.n_leaves, "paired": pr, "rules_text": text,
                         "uses_rules": (f"evet, önem payı {share:.0%}" if used else "hayır")}
        ctx["arm"][arm] = a
    H.save_csv(pd.DataFrame(paired_fixed), OUT / "paired_fixed.csv")
    if paired_resel:
        H.save_csv(pd.DataFrame(paired_resel), OUT / "paired_reselected.csv")
    ctx["four_groups"] = pd.concat(fg_all, ignore_index=True)
    H.save_csv(ctx["four_groups"], OUT / "four_groups.csv")
    ctx["conclusion"] = conclusion(ctx)
    cfg = {"created_at": datetime.now(timezone.utc).isoformat(), "split_file": str(T.SPLIT.relative_to(ROOT)),
           "split_sha256_lf": T.SPLIT_SHA256_LF, "holdout_used": False, "cv": "split v2 inner_fold (10)",
           "arms": list(arms), "grid": grid, "association_settings": assoc, "rule_target": TARGET,
           "rule_feature_definition": {"row": "row has all items of the rule",
                                       "accident": "at least one row of the accident has all items of the rule"},
           "versions": {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn", "scipy"]},
           "source_hashes": {n: T.sha256_lf(ROOT / n) for n in [
               "config.py", "src/association.py", "src/trees.py", "src/preprocessing.py", "experiments/ece_evaluation.py",
               "experiments/huseyin_tree_v2.py", "experiments/huseyin_association_rules.py",
               "experiments/huseyin_tree_v2_candidates.json", "experiments/irem_rule_features.py"]},
           "runtime_s": round(time.time() - t0, 1)}
    (OUT / "experiment_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    write_report(ctx)
    print(f"Yazildi: {OUT} ve {REPORT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--no-grid", action="store_true", help="kurallarla 1-SE yeniden secimi atla")
    ap.add_argument("--features-only", action="store_true", help="sadece 1. adim (fold kurallari, 0/1 sutunlar)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    main(a.arms, not a.no_grid, a.features_only, a.overwrite)
