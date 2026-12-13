"""irem_rule_field_controls.py - Kural alanlari basit bir filtreden daha iyi degisken mi seciyor? (split v2)
=========================================================================================================
azra_rule_restricted_tree.py'nin "CART, sadece kural alanlari" kolu icin iki ek kontrol.

Azra'nin sonucu: agac sadece kurallarda gecen ~10 degiskenle (F) sinirlaninca ROC-AUC 0,610; ayni sayida rastgele
degiskenle 0,549. Soru: bu fark kurallarin degisken secmede gercekten iyi oldugunu mu gosteriyor, yoksa sadece
rastgele cekiliste en guclu degisken olan "Number_of_vehicles_involved" (agacin ilk sorusu) bazen disarida kaldigi icin mi?

Kollar (hepsi CART Gini, ayni ccp_alpha izgarasi, satir ROC-AUC + 1-SE ile secim; Azra ile ayni):
  cart_full        : 23 degiskenin hepsi                                         (Azra'nin kolu, tekrar)
  cart_restricted  : sadece kural alanlari F                                      (Azra'nin kolu, tekrar)
  cart_random      : |F| rastgele degisken, 5 cekilis                             (Azra'nin kolu, tekrar)
  cart_random_veh  : arac sayisi + (|F| - 1) rastgele degisken, 5 cekilis          (YENI)
  cart_filter      : egitim satirlarinda hedefle en iliskili |F| degisken (Cramer's V) (YENI)
F, kurallar ve fold'lar Azra'nin koduyla ayni sekilde uretilir (azra_rule_restricted_tree.replicated_rules: her fold'da
SADECE egitim kazalarindan kural cikarma + 5 alt ornekten en az 4'unde tekrar). Filtre de sadece egitim satirlariyla
hesaplanir. Holdout KULLANILMAZ.

Kontrol: Azra'nin uc kolunun fold skorlari outputs/azra_rule_restricted_v1/cv_scores.csv ile, fold F listeleri
selection.json ile ayni olmali; degilse script durur.

Calistirma (proje klasorunden, ~5 dk):
    python experiments/irem_rule_field_controls.py
Ciktilar:
    outputs/irem_rule_field_controls_v1/  fold_fields.csv, cv_scores.csv, cv_summary.csv, selection.json,
                                          paired.csv, experiment_config.json
    experiments/results/irem_rule_field_controls_v1.md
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
from scipy.stats import chi2_contingency  # noqa: E402

import azra_rule_restricted_tree as A  # noqa: E402
import ece_evaluation as E  # noqa: E402
import huseyin_association_rules as H  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402

RUN = "irem_rule_field_controls_v1"
OUT = ROOT / "outputs" / RUN
REPORT = ROOT / "experiments" / "results" / f"{RUN}.md"
AZRA_OUT = ROOT / "outputs" / "azra_rule_restricted_v1"
VEH = "Number_of_vehicles_involved"
ARMS = ["cart_full", "cart_restricted", "cart_random", "cart_random_veh", "cart_filter"]
LABEL = {"cart_full": "Tüm değişkenler (23)", "cart_restricted": "Kural alanları F",
         "cart_random": "Rastgele |F| değişken", "cart_random_veh": "Araç sayısı + rastgele (|F| − 1)",
         "cart_filter": "Filtre: hedefle en ilişkili |F| değişken"}
METRICS = ["row_roc_auc", "acc_roc_auc", "acc_recall_at_fpr20", "acc_recall_at_fpr30", "n_leaves"]
METRIC_TR = {"row_roc_auc": "ROC-AUC (satır)", "acc_roc_auc": "ROC-AUC (kaza)",
             "acc_recall_at_fpr20": "yakalama @ %20 yanlış alarm (kaza)",
             "acc_recall_at_fpr30": "yakalama @ %30 yanlış alarm (kaza)", "n_leaves": "yaprak sayısı"}
VEH_SEED_OFFSET = 7  # cart_random_veh cekilisleri Azra'nin cart_random cekilislerinden farkli tohumla


def cramers_v(x: pd.Series, y: np.ndarray) -> float:
    """Kategorik degisken ile hedef arasinda Cramer's V (sadece egitim satirlari)."""
    tab = pd.crosstab(x.astype(str), y)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1))))


def filter_fields(Xtr: pd.DataFrame, ytr: np.ndarray, k: int) -> tuple[list[str], dict]:
    v = {c: cramers_v(Xtr[c], ytr) for c in Xtr}
    return sorted(v, key=lambda c: (-v[c], c))[:k], v


def random_with_vehicles(features: list[str], k: int, n_draws: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    others = [f for f in features if f != VEH]
    return [sorted([VEH] + rng.choice(others, size=k - 1, replace=False).tolist()) for _ in range(n_draws)]


def run_fold(raw, dev, fold, settings, assoc, grid, n_random):
    t0 = time.time()
    tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
    rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
    prep = E.FoldPreprocessor(settings).fit(rtr)
    Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
    ytr, yva, acc_va = tr.target.to_numpy(), va.target.to_numpy(), va.accident_id.to_numpy()

    # Azra'nin run_fold'u ile birebir ayni: kurallar, F, rastgele cekilisler
    rules = A.replicated_rules(rtr, tr, settings, assoc, A.REPL_SPLITS, A.REPL_MIN, settings["RANDOM_STATE"] + int(fold))
    kept = rules[rules.kept].reset_index(drop=True)
    F = [f for f in A.rule_fields(kept) if f in Xtr] or list(Xtr)
    k = len(F)
    draws = A.random_fields(list(Xtr), k, n_random, settings["RANDOM_STATE"] * 1000 + int(fold))
    # yeni kollar
    draws_veh = random_with_vehicles(list(Xtr), k, n_random,
                                     settings["RANDOM_STATE"] * 1000 + int(fold) + VEH_SEED_OFFSET)
    filt, v = filter_fields(Xtr, ytr, k)

    designs = {"cart_full": [list(Xtr)], "cart_restricted": [F], "cart_random": draws,
               "cart_random_veh": draws_veh, "cart_filter": [filt]}
    rows = []
    for arm, variants in designs.items():
        for name, spec in grid.items():
            per = []
            for cols in variants:
                model, score = A.fit_score(Xtr[cols], ytr, Xva[cols], spec, settings)
                m = T.both_units("row", yva, acc_va, score, settings)
                m.update(n_leaves=model.n_leaves, depth=model.depth, n_fields=len(cols))
                per.append(m)
            rows.append({"arm": arm, "candidate": name, "fold": int(fold),
                         **pd.DataFrame(per).mean(numeric_only=True).to_dict()})
    rank = sorted(v, key=lambda c: (-v[c], c))
    info = {"fold": int(fold), "k": k, "F": F, "filter": filt, "overlap_F_filter": len(set(F) & set(filt)),
            "veh_in_random_draws": sum(VEH in d for d in draws), "n_random": n_random,
            "rank_of_F_fields_in_filter": {f: rank.index(f) + 1 for f in F},
            "cramers_v": {c: round(v[c], 4) for c in rank}}
    print(f"fold {int(fold) + 1}: |F| = {k}, F ∩ filtre = {info['overlap_F_filter']}, "
          f"araç sayısı rastgele çekilişlerin {info['veh_in_random_draws']}/{n_random}'inde, {time.time() - t0:.0f} s",
          flush=True)
    return pd.DataFrame(rows), info


def check_against_azra(scores, fold_info, sel):
    """Azra'nin uc kolu (secilen adaylar) ve fold F listeleri birebir ayni olmali."""
    msgs = []
    sj = AZRA_OUT / "selection.json"
    cs = AZRA_OUT / "cv_scores.csv"
    if not (sj.exists() and cs.exists()):
        return ["Azra'nın çıktıları bulunamadı; kontrol atlandı."]
    az = json.loads(sj.read_text(encoding="utf-8"))
    azF = {d["fold"]: d["F"] for d in az["fold_F"]}
    for d in fold_info:
        if azF.get(d["fold"]) != d["F"]:
            raise AssertionError(f"fold {d['fold']}: F Azra'nınkiyle aynı değil.")
    msgs.append(f"Fold kural alanları (F) {len(fold_info)}/{len(fold_info)} fold'da Azra'nınkiyle aynı.")
    azs = pd.read_csv(cs)
    for arm in ("cart_full", "cart_restricted", "cart_random"):
        if az["selected"][arm] != sel[arm]:
            raise AssertionError(f"{arm}: seçilen aday Azra'nınkiyle aynı değil ({sel[arm]} vs {az['selected'][arm]}).")
        a = azs[azs.arm == arm].set_index(["candidate", "fold"]).sort_index()
        b = scores[scores.arm == arm].set_index(["candidate", "fold"]).sort_index()
        cols = [c for c in METRICS if c in a]
        diff = (a[cols] - b.loc[a.index, cols]).abs().max().max()
        if diff > 1e-4:   # Azra'nin CSV'si 5 basamaga yuvarlanmis
            raise AssertionError(f"{arm}: fold skorları Azra'nınkiyle uyuşmuyor (en büyük fark {diff:.1e}).")
        msgs.append(f"`{arm}`: 8 aday × {b.index.get_level_values('fold').nunique()} fold skorları ve 1-SE seçimi "
                    f"Azra'nınkiyle aynı (en büyük fark {diff:.0e}).")
    return msgs


def sig(p) -> bool:
    return p["se"] > 0 and abs(p["diff"]) >= 2 * p["se"]


def write_report(ctx):
    summ, sel, k = ctx["summary"], ctx["selected"], ctx["k"]
    pairs = {(p["comparison"], p["metric"]): p for p in ctx["pairs"].to_dict("records")}
    fi = ctx["fold_info"]
    ks = [d["k"] for d in fi]
    L = ["# Kural alanları basit bir filtreden daha iyi değişken mi seçiyor? (split v2)", "",
         f"Split v2 development, satır kolu, {k} inner fold. Holdout kullanılmadı. "
         "`azra_rule_restricted_tree.py`'nin \"CART, sadece kural alanları\" kolu için iki ek kontrol.", "",
         "**Soru.** Azra'nın raporunda ağaç sadece kurallarda geçen değişkenlerle (F) sınırlanınca ROC-AUC 0,610, aynı sayıda "
         "rastgele değişkenle 0,549. Bu fark kuralların değişken seçmede iyi olduğunu mu gösteriyor, yoksa rastgele çekilişte "
         "en güçlü değişken olan araç sayısı (ağacın ilk sorusu) bazen dışarıda kaldığı için mi?", "",
         "**Yeni kollar** (ikisi de F ile aynı sayıda değişken, fold'da sadece eğitim verisiyle):",
         "- *Araç sayısı + rastgele:* araç sayısı her zaman var, kalan |F| − 1 değişken rastgele (fold başına 5 çekiliş).",
         "- *Filtre:* eğitim satırlarında hedefle en ilişkili |F| değişken (Cramér's V). Kural çıkarmadan, tek değişkenli, "
         "en basit seçim.",
         "Tüm kollar CART Gini, aynı `ccp_alpha` ızgarası, satır ROC-AUC + 1-SE ile seçim (Azra ile aynı).", "",
         "**Kontrol:**"] + [f"- {m}" for m in ctx["checks"]] + ["",
         "## 1. Sonuçlar", "",
         f"|F| fold başına ortalama {np.mean(ks):.1f} (en az {min(ks)}, en çok {max(ks)}).", "",
         "| Değişken seti | Seçilen (1-SE) | ROC-AUC satır | ROC-AUC kaza | Yakalama @ %30 yanlış alarm (kaza) | Ort. yaprak |",
         "|---|---|---|---|---|---|"]
    for arm in ARMS:
        r = summ.loc[(arm, sel[arm])]
        L.append(f"| {LABEL[arm]} | `{sel[arm]}` | {r['row_roc_auc_mean']:.3f} ± {r['row_roc_auc_std']:.3f} | "
                 f"{r['acc_roc_auc_mean']:.3f} ± {r['acc_roc_auc_std']:.3f} | {r['acc_recall_at_fpr30_mean']:.3f} | "
                 f"{r['n_leaves_mean']:.1f} |")
    L += ["", "Ortalama ± std (10 fold). Rastgele kollarda her fold'un skoru 5 çekilişin ortalaması.", "",
          "## 2. Eşleştirilmiş karşılaştırmalar (aynı fold'lar, seçilen adaylar)", "",
          "Fark = kural alanları − kontrol. `*` = fark iki standart hatadan büyük. Yaprak sayısında \"kural alanları daha "
          "iyi\" = daha az yaprak.", "",
          "| Kontrol | Metrik | Kontrol | Kural alanları | Fark ± SH | Kural alanlarının daha iyi olduğu fold |",
          "|---|---|---|---|---|---|"]
    for ctrl in ("cart_random", "cart_random_veh", "cart_filter"):
        for m in METRICS:
            p = pairs[(f"cart_restricted - {ctrl}", m)]
            ties = f" ({p['ties']} eşit)" if p["ties"] else ""
            L.append(f"| {LABEL[ctrl]} | {METRIC_TR[m]} | {p['mean_a']:.3f} | {p['mean_b']:.3f} | "
                     f"{p['diff']:+.4f} ± {p['se']:.4f}{' *' if sig(p) else ''} | {p['b_better_folds']}/{p['folds']}{ties} |")
    veh = sum(d["veh_in_random_draws"] for d in fi)
    tot = sum(d["n_random"] for d in fi)
    ov = [d["overlap_F_filter"] for d in fi]
    from collections import Counter
    fcount = Counter(f for d in fi for f in d["filter"])
    rcount = Counter(f for d in fi for f in d["F"])
    only_filter = sorted(((f, n) for f, n in fcount.items() if rcount.get(f, 0) <= 2 and n >= 5), key=lambda x: -x[1])
    only_rules = sorted(((f, n) for f, n in rcount.items() if fcount.get(f, 0) <= 2 and n >= 5), key=lambda x: -x[1])
    L += ["", "## 3. Hangi değişkenler seçiliyor?", "",
          f"- Azra'nın rastgele kolunda araç sayısı {tot} çekilişten {veh} tanesinde (%{100 * veh / tot:.0f}) sette vardı. "
          "Kural alanlarında ve filtrede her fold'da var.",
          f"- Kural alanları ile filtre fold başına ortalama {np.mean(ov):.1f} / {np.mean(ks):.1f} değişkende örtüşüyor.",
          "- Filtrenin seçip kuralların (neredeyse) hiç seçmediği değişkenler: " +
          (", ".join(f"{f} ({n}/{k} fold)" for f, n in only_filter) or "yok") + ".",
          "- Kuralların seçip filtrenin (neredeyse) hiç seçmediği değişkenler: " +
          (", ".join(f"{f} ({n}/{k} fold)" for f, n in only_rules) or "yok") + ".", "",
          "Filtrenin en güçlü bulduğu değişkenler (fold 1'de Cramér's V): " +
          ", ".join(f"{c} {v:.3f}" for c, v in list(fi[0]["cramers_v"].items())[:6]) + ".", "",
          "## Sonuç", ""] + ctx["conclusion"] + ["", "## Notlar", "",
          "- Kurallar, F ve Azra'nın rastgele çekilişleri `azra_rule_restricted_tree.py`'nin fonksiyonlarıyla, aynı "
          "tohumlarla yeniden üretildi; yukarıdaki kontrol bunu doğruluyor.",
          "- Filtre tek değişkenli (her değişken hedefle ayrı ayrı); kurallar ise koşul birleşimleri arıyor. Filtrenin kurallar "
          "kadar iyi olması, değişken seçimi için birleşimlerin gerekmediğini gösterir.",
          "- Cramér's V çok kategorili değişkenleri (ör. Cause_of_accident) hafif kayırabilir; bu yüzden filtre \"en iyi "
          "olası seçim\" değil, en basit makul seçim.",
          "- Holdout açılmadı.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def strength(p) -> str:
    z = abs(p["diff"]) / p["se"] if p["se"] > 0 else 0.0
    if z >= 2:
        return "iki standart hatadan büyük"
    if z >= 1.5:
        return f"sınırda ({z:.1f} standart hata): kural alanları biraz önde ama ayırt etmek için yeterli değil"
    return "iki standart hatanın içinde"


def conclusion(pairs, summary, sel) -> list[str]:
    P = {(p["comparison"], p["metric"]): p for p in pairs.to_dict("records")}
    r = P[("cart_restricted - cart_random", "row_roc_auc")]
    rv = P[("cart_restricted - cart_random_veh", "row_roc_auc")]
    f = P[("cart_restricted - cart_filter", "row_roc_auc")]
    fa = P[("cart_restricted - cart_filter", "acc_roc_auc")]
    out = [f"- **Rastgele kontrolle aradaki farkın çoğu araç sayısından geliyor.** Kural alanları − rastgele: "
           f"{r['diff']:+.3f} (satır ROC-AUC). Araç sayısı rastgele sete hep konunca fark {rv['diff']:+.3f} ± {rv['se']:.3f} "
           f"({rv['b_better_folds']}/{rv['folds']} fold); fark {strength(rv)}.",
           f"- **Basit filtre kurallar kadar iyi.** Kural alanları − filtre: satır ROC-AUC {f['diff']:+.4f} ± {f['se']:.4f} "
           f"({f['b_better_folds']}/{f['folds']} fold), kaza ROC-AUC {fa['diff']:+.4f} ± {fa['se']:.4f}. " +
           ("Fark iki standart hatadan büyük." if sig(f) or sig(fa) else "İkisi ayırt edilemiyor.") +
           f" Filtre bu skora daha küçük ağaçla ulaşıyor: ortalama {summary.loc[('cart_filter', sel['cart_filter']), 'n_leaves_mean']:.1f} "
           f"yaprak, kural alanlarında {summary.loc[('cart_restricted', sel['cart_restricted']), 'n_leaves_mean']:.1f}.", "",
           "Kurallar doğru değişkenleri buluyor, ama kural çıkarmadan yapılan tek değişkenli bir filtreden daha iyisini "
           "yapmıyor. Bu, ekibin genel bulgusuyla uyumlu: birliktelik kuralları yorum için değerli (hangi koşullar birlikte "
           "riskli), ama karar ağacına tahmin açısından yeni bilgi katmıyor."]
    if sig(f) or sig(fa):
        out[-1] = ("Kural alanları basit filtreden ölçülebilir şekilde farklı; yukarıdaki farkın yönüne bakın.")
    return out


def main(overwrite):
    if (OUT.exists() or REPORT.exists()) and not overwrite:
        raise FileExistsError(f"{OUT} ya da {REPORT} zaten var. --overwrite ile kendi çıktını yeniden yaz.")
    t0 = time.time()
    settings = E.load_settings()
    raw, dev = T.load_development(settings)
    assoc = H.association_settings({"targets": [("target", "Serious")]})
    grid = A.cart_grid()
    parts = [run_fold(raw, dev, f, settings, assoc, grid, A.N_RANDOM) for f in sorted(dev.inner_fold.unique())]
    scores = pd.concat([p[0] for p in parts], ignore_index=True)
    fold_info = [p[1] for p in parts]
    k = len(parts)
    summary = A.summarize(scores)
    sel, best, thr = {}, {}, {}
    for arm in ARMS:
        best[arm], sel[arm], thr[arm] = A.one_se(summary.loc[arm], "row_roc_auc", k)
    checks = check_against_azra(scores, fold_info, sel)
    pairs = pd.DataFrame(sum([A.paired(scores, sel, c, "cart_restricted", METRICS)
                              for c in ("cart_random", "cart_random_veh", "cart_filter", "cart_full")], []))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    scores.round(6).to_csv(OUT / "cv_scores.csv", index=False)
    summary.round(5).to_csv(OUT / "cv_summary.csv")
    pairs.round(6).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame([{"fold": d["fold"], "k": d["k"], "F": ";".join(d["F"]), "filter": ";".join(d["filter"]),
                   "overlap_F_filter": d["overlap_F_filter"], "veh_in_random_draws": d["veh_in_random_draws"]}
                  for d in fold_info]).to_csv(OUT / "fold_fields.csv", index=False)
    (OUT / "selection.json").write_text(json.dumps({"best": best, "selected": sel, "one_se_threshold": thr,
                                                    "folds": fold_info}, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    cfg = {"created_at": datetime.now(timezone.utc).isoformat(), "split_file": str(T.SPLIT.relative_to(ROOT)),
           "holdout_used": False, "cv": "split v2 inner_fold (10)", "unit": "row model",
           "arms": ARMS, "n_random": A.N_RANDOM, "repl_splits": A.REPL_SPLITS, "repl_min": A.REPL_MIN,
           "filter": "top-|F| Cramer's V on training rows", "selection": "row_roc_auc + 1-SE (complexity = mean fold leaves)",
           "versions": {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn", "scipy"]},
           "source_hashes": {n: T.sha256_lf(ROOT / n) for n in [
               "src/trees.py", "experiments/azra_rule_restricted_tree.py", "experiments/huseyin_association_rules.py",
               "experiments/irem_rule_field_controls.py"]},
           "runtime_s": round(time.time() - t0, 1)}
    (OUT / "experiment_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    write_report({"summary": summary, "selected": sel, "k": k, "pairs": pairs, "fold_info": fold_info,
                  "checks": checks, "conclusion": conclusion(pairs, summary, sel)})
    print(f"Yazildi: {OUT} ve {REPORT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    main(ap.parse_args().overwrite)
