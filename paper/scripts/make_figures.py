"""Regenerates the figures in paper/figures from the repository outputs.

Run from the repository root:  python paper/scripts/make_figures.py
Step 1 recomputes the final tree's development OOF and hold-out scores (split v2, fixed model; no decision is made).
Step 2 draws the PDF figures.
"""
from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "paper" / "scripts" / "_scores"
TMP.mkdir(exist_ok=True)

# ---- 1. scores ----
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
os.chdir(ROOT)
import numpy as np, pandas as pd
import accident_split_v2 as S, ece_evaluation as E, huseyin_tree_v2 as T
from src.data_loader import load_raw
from src.utils import deep_merge
from sklearn.metrics import roc_auc_score
SPEC = {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0015}
st = E.load_settings()
st = deep_merge(st, {"CLASSIFICATION": {"imbalance_method": "class_weight", "class_weight": "balanced", "decision_threshold": 0.5}})
raw = load_raw(st["DATA_PATH"], st["TARGET_COLUMN"]).reset_index(drop=True)
plan = S.load_plan(T.SPLIT, raw, st)
dev = plan[plan.partition == "development"].reset_index(drop=True)
hold = plan[plan.partition == "holdout"].reset_index(drop=True)
rdev, rhold = raw.iloc[dev.row_id], raw.iloc[hold.row_id]
prep = E.FoldPreprocessor(st).fit(rdev)
Xd, Xh = prep.transform(rdev).reset_index(drop=True), prep.transform(rhold).reset_index(drop=True)
model, score, cols = T.fit_predict(Xd, dev.target.to_numpy(), Xh, SPEC, st)
pd.DataFrame({"accident_id": hold.accident_id, "target": hold.target, "p": score}).to_csv(TMP / "holdout_scores.csv", index=False)
print("holdout row AUC", roc_auc_score(hold.target == "Serious", score), model.n_leaves)
# dev OOF
oof = []
for f in sorted(dev.inner_fold.unique()):
    tr, va = dev[dev.inner_fold != f], dev[dev.inner_fold == f]
    p = E.FoldPreprocessor(st).fit(raw.iloc[tr.row_id])
    a, b = p.transform(raw.iloc[tr.row_id]).reset_index(drop=True), p.transform(raw.iloc[va.row_id]).reset_index(drop=True)
    m, s, _ = T.fit_predict(a, tr.target.to_numpy(), b, SPEC, st)
    oof.append(pd.DataFrame({"fold": f, "accident_id": va.accident_id.to_numpy(), "target": va.target.to_numpy(), "p": s}))
oof = pd.concat(oof); oof.to_csv(TMP / "dev_oof.csv", index=False)
print("dev pooled AUC", roc_auc_score(oof.target == "Serious", oof.p))


# ---- 2. figures ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
R = str(ROOT / "outputs") + "/"
SP = str(TMP) + "/"
F = str(ROOT / "paper" / "figures") + "/"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# Same typeface as the IEEEtran body text (Times design): STIX ships with matplotlib and embeds cleanly
plt.rcParams.update({"font.serif": ["STIXGeneral", "Times New Roman"], "mathtext.fontset": "stix"})
C1, C2, C3, C4, GR = "#1f4e79", "#c0504d", "#5b9b45", "#d08a1f", "#8c8c8c"
W = 3.45

# 1+2. EDA wide figure: class distribution, Cramer's V, light x vehicles
cd = pd.read_csv(R + "baseline/01_eda/class_distribution.csv", encoding="utf-8-sig")
cv = pd.read_csv(R + "baseline/01_eda/feature_association_cramers_v.csv", encoding="utf-8-sig").head(10)
lv = pd.read_csv(R + "huseyin_association_v2_insights/light_by_vehicles.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.95), gridspec_kw={"width_ratios": [0.8, 1.25, 1.35]})
lab = ["Slight", "Serious", "Fatal"]
b = ax[0].bar(lab, cd["count"], color=[GR, C4, C2], width=0.65)
for r, c, s_ in zip(b, cd["count"], cd["share_%"]):
    ax[0].text(r.get_x() + r.get_width() / 2, c + 200, f"{c:,}\n({s_:.1f}%)", ha="center", va="bottom", fontsize=5.8)
ax[0].set_ylim(0, 14500); ax[0].set_ylabel("Records"); ax[0].set_title("(a) Severity classes (raw)")
ren = {"Number_of_vehicles_involved": "No. of vehicles", "Number_of_casualties": "No. of casualties*",
       "Area_accident_occured": "Area", "Types_of_Junction": "Junction type", "Age_band_of_driver": "Driver age band"}
names = [ren.get(n, n.replace("_", " ")) for n in cv["feature"]]
cols = [C2 if "casualties" in n else C1 for n in names]
ax[1].barh(names[::-1], cv["cramers_v"][::-1], color=cols[::-1])
ax[1].set_xlabel("Cramér's V with severity"); ax[1].set_title("(b) Strongest single associations")
lights = ["Daylight", "Darkness - lights lit", "Darkness - no lighting"]
x = np.arange(3); w = 0.38
for i, (veh, col) in enumerate([("single vehicle", C2), ("2+ vehicles", C1)]):
    d = lv[lv.vehicles == veh].set_index("light").loc[lights]
    bars = ax[2].bar(x + (i - .5) * w, d.serious_rate * 100, w, color=col, label=veh.capitalize())
    for bb, n, r in zip(bars, d.accidents, d.serious_rate):
        ax[2].text(bb.get_x() + w / 2, r * 100 + 1, f"{n}", ha="center", fontsize=5.3)
ax[2].axhline(17.1, color=GR, ls="--", lw=.8, label="Base rate 17.1%")
ax[2].set_xticks(x, ["Daylight", "Dark,\nlights lit", "Dark,\nno lighting"]); ax[2].set_ylabel("Serious/fatal accidents (%)")
ax[2].set_ylim(0, 75); ax[2].legend(frameon=False, loc="upper left"); ax[2].set_title("(c) Light × vehicles (accidents)")
plt.tight_layout(pad=0.3, w_pad=1.0); plt.savefig(F + "eda.pdf"); plt.close()

# 3. candidate selection (row arm)
cs = pd.read_csv(R + "huseyin_tree_v2/row/cv_summary.csv", encoding="utf-8-sig")
best = cs.row_roc_auc_mean.max(); se = cs.loc[cs.row_roc_auc_mean.idxmax(), "row_roc_auc_std"] / np.sqrt(10)
fig, ax = plt.subplots(figsize=(W, 2.0))
fam = {"CART gini + ccp_alpha": (C1, "o"), "CART entropy + ccp_alpha": (C3, "s"), "CART gini + max_depth": (C4, "^"),
       "C4.5 + pessimistic pruning": (C2, "D"), "C4.5 unpruned (config)": (GR, "v")}
for f, (c, m) in fam.items():
    d = cs[cs.family == f]
    ax.errorbar(d.n_leaves, d.row_roc_auc_mean, yerr=d.row_roc_auc_std / np.sqrt(10), fmt=m, color=c, ms=3.2,
                elinewidth=.6, capsize=1.2, label=f.replace("ccp_alpha", r"$\alpha$").replace(" (config)", ""))
ax.axhspan(best - se, best, color=C1, alpha=.08, lw=0); ax.axhline(best - se, color=C1, lw=.6, ls=":")
sel = cs[cs.candidate == "CART_gini_ccp_0p0015"].iloc[0]
ax.annotate("selected (10 leaves)", (sel.n_leaves, sel.row_roc_auc_mean), (1.6, 0.633), fontsize=6,
            arrowprops=dict(arrowstyle="->", lw=.6))
ax.text(2500, best - se - 0.008, "1-SE threshold", fontsize=5.5, color=C1, ha="right")
ax.set_xscale("log"); ax.set_xlabel("Number of leaves (log scale)")
ax.set_ylabel("10-fold ROC-AUC (row)"); ax.legend(frameon=False, fontsize=5.4, loc="lower left", ncol=1)
ax.set_ylim(0.47, 0.64)
plt.tight_layout(pad=0.3); plt.savefig(F + "selection.pdf"); plt.close()

# 4. ROC curves dev OOF & holdout, row & accident
oof = pd.read_csv(SP + "dev_oof.csv"); ho = pd.read_csv(SP + "holdout_scores.csv")
def acc(df):
    g = df.groupby("accident_id")
    return g.target.apply(lambda s: (s == "Serious").any()).values, g.p.max().values
fig, ax = plt.subplots(1, 2, figsize=(W, 1.95), sharey=True)
for a, (df, title) in zip(ax, [(oof, "(a) Development (OOF)"), (ho, "(b) Hold-out (once)")]):
    for (y, s), lab_, col in [(((df.target == "Serious").values, df.p.values), "row", C1), (acc(df), "accident", C2)]:
        fpr, tpr, thr = roc_curve(y, s)
        a.plot(fpr, tpr, color=col, lw=1, label=f"{lab_} ({roc_auc_score(y, s):.3f})")
        pr = s >= 0.5
        a.plot((pr & ~y).sum() / (~y).sum(), (pr & y).sum() / y.sum(), "o", color=col, ms=3.5, mfc="white")
    a.plot([0, 1], [0, 1], color=GR, lw=.6, ls="--"); a.set_title(title); a.set_xlabel("False-positive rate")
    a.legend(frameon=False, loc="lower right", fontsize=5.8, title="AUC", title_fontsize=5.8); a.set_aspect("equal")
ax[0].set_ylabel("True-positive rate")
plt.tight_layout(pad=0.3); plt.savefig(F + "roc.pdf"); plt.close()

# 5. threshold sensitivity (dev OOF, rows)
fig, ax = plt.subplots(figsize=(W, 1.6))
ts = np.linspace(0.30, 0.70, 161); y = (oof.target == "Serious").values; s = oof.p.values
rec = [((s >= t) & y).sum() / y.sum() for t in ts]; prec = [((s >= t) & y).sum() / max((s >= t).sum(), 1) for t in ts]
fl = [(s >= t).mean() for t in ts]
ax.plot(ts, rec, color=C2, lw=1.1, label="recall (serious)"); ax.plot(ts, prec, color=C1, lw=1.1, label="precision (serious)")
ax.plot(ts, fl, color=GR, lw=.9, ls="--", label="share flagged")
ax.axvline(0.5, color="k", lw=.5, ls=":"); ax.text(0.505, 0.9, r"$\tau=0.5$", fontsize=6)
ax.set_xlabel(r"Decision threshold $\tau$ on $\hat{p}$(serious)"); ax.set_ylabel("Rate (rows)")
ax.legend(frameon=False, fontsize=5.8, loc="upper right"); ax.set_ylim(0, 1.02)
plt.tight_layout(pad=0.3); plt.savefig(F + "threshold.pdf"); plt.close()

# 6. cross-fit lift discovery vs held-out (accident grouped)
cf = pd.read_csv(R + "huseyin_association_v2_accident/crossfit_rules.csv", encoding="utf-8-sig")
cf = cf[(cf.scheme == "accident-grouped") & (cf.target == "target=Serious") & cf.val_lift.notna()]
sv = cf.antecedent.str.contains("Number_of_vehicles_involved=1")
fig, ax = plt.subplots(figsize=(W, 1.85))
ax.scatter(cf.disc_lift[sv], cf.val_lift[sv], s=7, color=C2, alpha=.7, lw=0, label="contains single vehicle")
ax.scatter(cf.disc_lift[~sv], cf.val_lift[~sv], s=9, color=C1, alpha=.8, marker="s", lw=0, label="other rules")
lim = [0, max(cf.disc_lift.max(), cf.val_lift.max()) + .2]
ax.plot(lim, lim, color=GR, lw=.6, ls="--"); ax.axhline(1, color="k", lw=.5, ls=":")
ax.set_xlabel("Lift on discovery folds"); ax.set_ylabel("Lift on held-out fold"); ax.legend(frameon=False, fontsize=5.8)
ax.set_xlim(1, lim[1]); ax.set_ylim(0, lim[1])
plt.tight_layout(pad=0.3); plt.savefig(F + "crossfit.pdf"); plt.close()

# 7. accident-level feature selection (experiments/accident_rule_selection.py)
sm = pd.read_csv(R + "accident_rule_selection_v1/summary.csv", index_col=0)
arms = [("full", "All features"), ("rule_kept", "Rule fields, replicated rules"), ("random_kept", "Random, same count"),
        ("rule_all", "Rule fields, all BH rules"), ("random_all", "Random, same count")]
cols_ = {"full": C1, "rule_kept": C3, "rule_all": C3, "random_kept": GR, "random_all": GR}
fig, ax = plt.subplots(figsize=(W, 1.25))
yy = np.array([4.6, 3.3, 2.5, 1.0, 0.2])
for y_, (k, lab_) in zip(yy, arms):
    m, sd, nf = sm.loc[k, "acc_roc_auc_mean"], sm.loc[k, "acc_roc_auc_std"], sm.loc[k, "n_fields_mean"]
    ax.errorbar(m, y_, xerr=sd / np.sqrt(10), fmt="o", color=cols_[k], ms=3.5, elinewidth=.8, capsize=1.5)
    ax.text(m + sd / np.sqrt(10) + 0.003, y_, f"{m:.3f}", va="center", fontsize=6.3)
    ax.text(0.4985, y_, f"{lab_} ({nf:.1f})" if k != "full" else f"{lab_} (23)", va="center", ha="right", fontsize=6.3)
ax.axvline(0.5, color=GR, lw=.6, ls="--"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(0.5, 0.65); ax.set_ylim(-0.4, 5.1)
ax.set_xlabel("Dev. CV ROC-AUC, accident model (mean $\\pm$ SE)"); ax.set_xticks([0.50, 0.55, 0.60, 0.65])
plt.tight_layout(pad=0.3); plt.subplots_adjust(left=0.42); plt.savefig(F + "accident_selection.pdf"); plt.close()

yb = (oof.target == "Serious").values
for t in [0.45, 0.475, 0.5]:
    print(t, ((oof.p >= t) & yb).sum() / yb.sum())
