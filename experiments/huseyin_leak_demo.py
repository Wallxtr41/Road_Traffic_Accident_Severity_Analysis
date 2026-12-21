"""huseyin_leak_demo.py - Eski (v1, satir bazli) split'teki sizintiyi sayilarla ve gercek bir ornekle gosterir
==========================================================================================================
Sunumun giris slaytlari icin. Model secmez, hicbir ayari degistirmez.

  1. Kaza kimligi: accident_split_v2.make_accident_id (ham sirada ardisik ve 7 kaza sutununda ayni satirlar
     = ayni kaza). Tum dosya icin kaza boyutu dagilimi, karisik siddetli kaza sayisi, ardisik satir uyumu.
  2. v1 split'i (outputs/ece_shared_split_v1, satir bazli 80/20): kac kaza iki tarafa bolunmus, v1 holdout
     satirlarinin kacinin ayni kazadan bir satiri development'ta, o satirin etiketini kopyalamak ne kadar
     dogru. Bu kisim sadece eski split'in etiketlerini sayar (v1 holdout satirlarinin bir kismi bugunku v2
     holdout'unda); hicbir model egitilmez ve hicbir karar bu sayilara gore verilmez.
  3. Ornek: ayni kazanin iki satiri, v1'de biri development biri holdout'ta; ikisi de v2 development'ta.
  4. Sizintinin skora etkisi, SADECE v2 development'ta: ayni agac (final satir modeli, CART gini
     ccp_alpha=0.0015) ve budanmamis CART, (a) satir bazli StratifiedKFold(10) ile, (b) split v2'nin kaza bazli
     inner_fold'lari ile. Onisleme her fold'un egitim satirlarinda ogrenilir (FoldPreprocessor).

Calistirma (proje klasorunden):
    python experiments/huseyin_leak_demo.py
Ciktilar:
    outputs/huseyin_leak_demo/facts.json
    experiments/results/huseyin_leak_demo.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import accident_split_v2 as S  # noqa: E402
import ece_evaluation as E  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
from src.preprocessing import fix_typos  # noqa: E402

OUT = ROOT / "outputs" / "huseyin_leak_demo"
REPORT = ROOT / "experiments" / "results" / "huseyin_leak_demo.md"
EXAMPLE_ROWS = (592, 593)
SHOW_COLS = S.ACCIDENT_KEY + ["Age_band_of_driver", "Sex_of_driver", "Driving_experience", "Type_of_vehicle",
                              "Vehicle_driver_relation", "Educational_level"]
SEED = 42


def accident_facts(raw, sev, acc):
    sizes = pd.Series(acc).value_counts()
    nv = raw.groupby(acc)["Number_of_vehicles_involved"].first()
    same = acc[1:] == acc[:-1]
    agree = sev[1:] == sev[:-1]
    return {"n_rows": int(len(raw)), "n_accidents": int(acc.max() + 1),
            "accident_size_counts": {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
            "rows_per_accident": float(len(raw) / (acc.max() + 1)),
            "same_accident_adjacent_pairs": int(same.sum()),
            "severity_agreement_same_accident": float(agree[same].mean()),
            "severity_agreement_other_adjacent": float(agree[~same].mean()),
            "accidents_with_mixed_severity": int(pd.Series(sev).groupby(acc).nunique().gt(1).sum()),
            "share_accidents_rows_gt_vehicles": float((sizes.sort_index().to_numpy() > nv.to_numpy()).mean())}


def v1_leak_facts(acc, serious, v1):
    if not np.array_equal(v1.row_id.to_numpy(), np.arange(len(acc))):
        raise ValueError("v1 split rows do not match the raw file.")
    dev = (v1.partition == "development").to_numpy()
    df = pd.DataFrame({"acc": acc, "dev": dev, "ser": serious})
    in_dev = set(df.loc[df.dev, "acc"])
    hold = df[~df.dev]
    twin = hold["acc"].isin(in_dev).to_numpy()
    dev_rate = df[df.dev].groupby("acc")["ser"].mean()
    h = hold[twin].assign(twin_rate=lambda d: d["acc"].map(dev_rate))
    sides = df.groupby("acc")["dev"].nunique()
    return {"v1_development_rows": int(dev.sum()), "v1_holdout_rows": int((~dev).sum()),
            "accidents_on_both_sides": int((sides > 1).sum()),
            "holdout_rows_with_same_accident_row_in_development": int(twin.sum()),
            "share_holdout_rows_with_twin": float(twin.mean()),
            "holdout_serious_rows": int(hold["ser"].sum()), "holdout_serious_rows_with_twin": int(h["ser"].sum()),
            "copy_twin_label_accuracy": float(((h["twin_rate"] >= 0.5) == h["ser"]).mean()),
            "copy_twin_label_roc_auc": float(roc_auc_score(h["ser"], h["twin_rate"]))}


def cv_compare(raw, dev, settings):
    """Ayni development satirlari, ayni modeller; sadece fold'lama farkli."""
    final_name, final_spec = next(iter(json.loads(T.CAND_JSON.read_text(encoding="utf-8"))["row"].items()))
    specs = {f"final row tree ({final_name})": final_spec, "unpruned CART": {**final_spec, "ccp_alpha": 0.0}}
    y = dev.target.to_numpy()
    row_folds = np.full(len(dev), -1)
    for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        row_folds[va] = k
    schemes = {"row-level StratifiedKFold(10)": row_folds, "accident-grouped (split v2 inner_fold)":
               dev.inner_fold.to_numpy()}
    out = []
    for scheme, folds in schemes.items():
        spanning = int((pd.Series(folds).groupby(dev.accident_id.to_numpy()).nunique() > 1).sum())
        aucs = {n: [] for n in specs}
        for f in sorted(np.unique(folds)):
            tr, va = dev[folds != f], dev[folds == f]
            rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
            prep = E.FoldPreprocessor(settings).fit(rtr)
            Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
            for n, spec in specs.items():
                _, score, _ = T.fit_predict(Xtr, tr.target.to_numpy(), Xva, spec, settings)
                aucs[n].append(roc_auc_score(va.target.to_numpy() == "Serious", score))
        for n, a in aucs.items():
            out.append({"model": n, "folds": scheme, "accidents_split_across_folds": spanning,
                        "roc_auc_mean": float(np.mean(a)), "roc_auc_std": float(np.std(a, ddof=1))})
        print(f"{scheme}: done", flush=True)
    return out


def build_md(f) -> str:
    a, v, ex = f["accidents"], f["v1_leak"], f["example"]
    L = ["# Eski satir bazli split'teki sizinti: sayilar ve gercek bir ornek", "",
         "Script uretir: `experiments/huseyin_leak_demo.py`. Model secimi yok; skor karsilastirmasi sadece v2 "
         "development'ta.", "",
         "## Kazalar nasil bulundu", "",
         f"Ham dosyada, orijinal sirada, su 7 sutunun hepsi bir onceki satirla ayni ise satir ayni kazaya ait sayilir: "
         f"{', '.join(S.ACCIDENT_KEY)}. Siddet (etiket) kullanilmaz. Satir silinmez/birlestirilmez; her satira bir "
         "accident_id verilir.", "",
         f"- {a['n_rows']:,} satir -> {a['n_accidents']:,} kaza (kaza basina {a['rows_per_accident']:.2f} satir).",
         f"- Kaza boyutu: " + ", ".join(f"{k} satir: {n:,}" for k, n in a["accident_size_counts"].items()) + ".",
         f"- Ayni kazanin ardisik satirlari siddeti %{100 * a['severity_agreement_same_accident']:.1f} paylasiyor "
         f"(diger ardisik ciftlerde %{100 * a['severity_agreement_other_adjacent']:.1f}).",
         f"- Siddeti karisik kaza: {a['accidents_with_mixed_severity']} / {a['n_accidents']:,}.",
         f"- Satir sayisi arac sayisindan fazla olan kaza: %{100 * a['share_accidents_rows_gt_vehicles']:.0f} "
         "(gruplama cikarimdir, kusursuz degil).", "",
         "## Eski split (v1, satir bazli 80/20)", "",
         f"- {v['accidents_on_both_sides']:,} kaza hem development hem holdout tarafina dusmus.",
         f"- v1 holdout satirlarinin {v['holdout_rows_with_same_accident_row_in_development']:,} / "
         f"{v['v1_holdout_rows']:,} tanesinin (%{100 * v['share_holdout_rows_with_twin']:.1f}) ayni kazadan bir satiri "
         "development'ta.",
         f"- Ciddi holdout satirlari: {v['holdout_serious_rows_with_twin']} / {v['holdout_serious_rows']}.",
         f"- Bu satirlarda development'taki ikizin etiketini kopyalamak %{100 * v['copy_twin_label_accuracy']:.1f} "
         f"dogru (ROC-AUC {v['copy_twin_label_roc_auc']:.3f}).", "",
         f"## Ornek: ham satir {ex['rows'][0]} ve {ex['rows'][1]} (ayni kaza)", "",
         f"v1'de: satir {ex['rows'][0]} = {ex['v1_partition'][0]}, satir {ex['rows'][1]} = {ex['v1_partition'][1]}. "
         "v2'de ikisi de ayni tarafta.", "",
         "| sutun | " + " | ".join(f"satir {r}" for r in ex["rows"]) + " |", "|---|---|---|"]
    for col, vals in ex["values"].items():
        L.append(f"| {col} | " + " | ".join(str(x) for x in vals) + " |")
    L += ["", "## Sizintinin skora etkisi (sadece v2 development, ayni satirlar)", "",
          "| model | fold'lama | fold'lara bolunen kaza | ROC-AUC |", "|---|---|--:|--|"]
    for r in f["cv"]:
        L.append(f"| {r['model']} | {r['folds']} | {r['accidents_split_across_folds']:,} | "
                 f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f} |")
    L += ["", "Satir bazli fold'lar skoru biraz sisiriyor; budanmis kucuk agac tek tek kazalari ezberleyemedigi icin "
          "fark kucuk, ama satir bazli sayilara guvenilemez.", ""]
    return "\n".join(L)


def main():
    settings = E.load_settings()
    raw, dev = T.load_development(settings)
    acc = S.make_accident_id(raw)
    sev = fix_typos(raw)[settings["TARGET_COLUMN"]].astype(str).to_numpy()
    serious = (E.target_labels(raw, settings).reset_index(drop=True) == "Serious").to_numpy()
    v1 = pd.read_csv(S.V1_SPLIT)
    plan_v2 = pd.read_csv(T.SPLIT)
    r0, r1 = EXAMPLE_ROWS
    if acc[r0] != acc[r1] or (acc == acc[r0]).sum() != 2:
        raise ValueError("Example rows are not one two-row accident.")
    if set(plan_v2.loc[list(EXAMPLE_ROWS), "partition"]) != {"development"}:
        raise ValueError("Example rows must both be in v2 development.")
    facts = {
        "accidents": accident_facts(raw, sev, acc),
        "v1_leak": v1_leak_facts(acc, serious, v1),
        "example": {"rows": list(EXAMPLE_ROWS), "accident_id": int(acc[r0]),
                    "v1_partition": v1.loc[list(EXAMPLE_ROWS), "partition"].tolist(),
                    "values": {c: raw.loc[list(EXAMPLE_ROWS), c].astype(str).tolist()
                               for c in SHOW_COLS + [settings["TARGET_COLUMN"]]}},
        "cv": cv_compare(raw, dev, settings),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT.write_text(build_md(facts), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
