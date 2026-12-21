"""Development-only comparison using the team's verified accident split and tree."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import huseyin_tree_v2 as tree
import huseyin_association_rules as association

OUT = tree.ROOT / "outputs" / "ece_rules_v2"
METHODS = ("tree", "apriori", "contrast", "multi")


def flags(frame, ids, rules):
    """Every condition must hold on the same row before aggregation."""
    result = {}
    for i, pairs in enumerate(rules.item_pairs):
        hit = np.ones(len(frame), dtype=bool)
        for field, value in pairs:
            hit &= frame[field].to_numpy() == value
        result[f"rule_{i}"] = pd.Series(hit).groupby(ids).any().astype(int)
    return pd.DataFrame(result, index=np.unique(ids))


def discover(x, train):
    settings = association.association_settings()
    settings["targets"] = [("target", "Serious")]
    feats = association.select_features(list(x), settings["features"])
    mined = association.mine_targets(x.assign(target=train.target.to_numpy()), feats,
                                     settings, units=train.accident_id.to_numpy())
    result = next(iter(mined.values()))
    candidates = result["candidates"].copy()
    n_pos = result["meta"]["n_target"]
    n_neg = result["meta"]["N"] - n_pos
    candidates["gap"] = (candidates.count_XT / n_pos -
                         (candidates.count_X - candidates.count_XT) / n_neg)
    # Descriptive contrast ranking within the same frequent candidate pool.
    eligible = candidates[candidates.passes_support & candidates.significant &
                          (candidates.count_X >= settings["min_antecedent_count"]) &
                          (candidates.gap > 0) & (candidates.n_conditions >= 2)]
    contrast = eligible.sort_values(["gap","rule_key"], ascending=[False, True]).head(5)
    primary = result["rules"].query("n_conditions >= 2")
    return {"apriori": primary, "contrast": contrast}


def multi_rules(x, train):
    """Rank pairs by severe-vs-slight prevalence within multi-vehicle accidents."""
    mask = x.Number_of_vehicles_involved.ne("1").to_numpy()
    frame = x.loc[mask].drop(columns="Number_of_vehicles_involved")
    ids = train.accident_id.to_numpy()[mask]
    y = train.target.to_numpy()[mask] == "Serious"
    settings = association.association_settings()
    settings["max_antecedent_len"] = 2
    matrix, names = association.build_items(frame, list(frame), ("Missing", "Rare", "Other", "Unknown"))
    cand, meta = association.mine_rules_units(matrix, names, ids, y, "target=Serious", settings)
    subset = cand[(cand.n_conditions == 2) & (cand.count_X >= 100) & cand.passes_support].copy()
    pos = meta["n_target"]
    neg = meta["N"] - pos
    subset["gap"] = subset.count_XT / pos - (subset.count_X-subset.count_XT) / neg
    subset["item_pairs"] = subset["items"].map(
        lambda items: tuple(tuple(names[i].split("=",1)) for i in items))
    subset["rule_key"] = "Multiple vehicles AND " + subset.antecedent
    return subset[subset.gap > 0].sort_values(["gap","rule_key"],ascending=[False,True]).head(5)



def run():
    cfg = tree.E.load_settings()
    raw, dev = tree.load_development(cfg)
    spec = next(iter(json.loads(tree.CAND_JSON.read_text())["accident"].values()))
    predictions, metrics, descriptions = [], [], []
    for fold, valid in dev.groupby("inner_fold"):
        train = dev[dev.inner_fold != fold]
        a, b = train.accident_id.to_numpy(), valid.accident_id.to_numpy()
        assert not np.intersect1d(a,b).size
        prep = tree.E.FoldPreprocessor(cfg).fit(raw.iloc[train.row_id])
        x = prep.transform(raw.iloc[train.row_id]).reset_index(drop=True)
        z = prep.transform(raw.iloc[valid.row_id]).reset_index(drop=True)
        encoder = tree.AccidentFeatures().fit(x)
        train_x, valid_x = encoder.transform(x,a), encoder.transform(z,b)
        train_y = tree.accident_target(train.target.to_numpy(),a)
        valid_y = tree.accident_target(valid.target.to_numpy(),b)
        y = valid_y.eq("Serious").astype(int).to_numpy()
        pred = pd.DataFrame({"fold":fold,"severe":y},index=valid_y.index)
        choices = discover(x,train)
        choices["multi"] = multi_rules(x,train)
        pred["multi_vehicle"] = valid_x.Number_of_vehicles_involved.ne("1").astype(int)
        for method in METHODS:
            tr, va = train_x, valid_x
            if method != "tree":
                rules = choices[method]
                extra = flags(z,b,rules)
                fit_extra = flags(x,a,rules)
                if method == "multi":
                    fit_extra.loc[train_x.Number_of_vehicles_involved.eq("1")] = 0
                    extra.loc[valid_x.Number_of_vehicles_involved.eq("1")] = 0
                pred[method+"_hit"] = extra.any(axis=1).astype(int)
                tr, va = tr.join(fit_extra), va.join(extra)
                for i, rule in enumerate(rules.itertuples()):
                    mask = extra.iloc[:,i].to_numpy(dtype=bool)
                    eligible = pred.multi_vehicle.eq(1).to_numpy() if method=="multi" else np.ones(len(y),bool)
                    descriptions.append(dict(fold=fold,method=method,rule=rule.rule_key,
                        train_lift=rule.lift,train_n=rule.count_X,validation_n=mask.sum(),
                        validation_severe=y[mask].sum(),train_gap=getattr(rule,"gap",np.nan),
                        val_gap=mask[(y==1)&eligible].mean()-mask[(y==0)&eligible].mean()))
            assert tr.index.equals(train_y.index) and va.index.equals(valid_y.index)
            model, score, _ = tree.fit_predict(tr,train_y.to_numpy(),va,spec,cfg)
            pred[method] = score
            row = dict(fold=fold,method=method,auc=roc_auc_score(y,score),
                       leaves=model.n_leaves,features_used=sum(
                           name.startswith("rule_") and value>0
                           for name,value in model.feature_importance().items()))
            for fpr in tree.FPR_POINTS:
                row[f"recall_fpr{int(100*fpr)}"] = tree.recall_at_fpr(y,score,fpr)
            metrics.append(row)
        predictions.append(pred)
        print("Completed fold",fold,flush=True)
    oof = pd.concat(predictions).sort_index().rename_axis("accident_id")
    assert oof.index.is_unique and len(oof)==dev.accident_id.nunique() and not oof.isna().any().any()
    folds = pd.DataFrame(metrics)
    summary = folds.groupby("method").mean().drop(columns="fold")
    base = oof.tree.ge(.5)
    groups = []
    for method in METHODS[1:]:
        rule = oof[method+"_hit"].eq(1)
        for label,mask in [("both",base & rule),("tree_only",base & ~rule),
                           ("rules_only",~base & rule),("neither",~base & ~rule)]:
            n = mask.sum()
            severe = oof.loc[mask,"severe"].sum()
            groups.append(dict(method=method,group=label,n=n,severe=severe,slight=n-severe,
                               share=severe/n if n else np.nan))
    summary["changed_labels_at_05"] = [int((oof[m].ge(.5)!=base).sum()) for m in summary.index]
    rules = pd.DataFrame(descriptions)
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        for name, table in {"development_oof":oof.reset_index(),"folds":folds,
                            "summary":summary.reset_index(),"rules":rules,
                            "four_groups":pd.DataFrame(groups)}.items():
            table.to_csv(folder/(name+".csv"),index=False)
        folder.rename(OUT)
    print(summary.to_string(),pd.DataFrame(groups).to_string(),sep="\n")


if __name__ == "__main__":
    run()
