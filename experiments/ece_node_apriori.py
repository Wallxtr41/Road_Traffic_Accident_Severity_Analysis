"""Restricted CART and within-node Apriori on shared accident-level development folds."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import huseyin_tree_v2 as tree
import huseyin_association_rules as association
from ece_rules_v2 import discover, flags

OUT = tree.ROOT / "outputs" / "ece_node_apriori"
MIN_GROUPS = 100
REPEATS = 10


def scores(y, score):
    result = {"auc": roc_auc_score(y, score)}
    for rate in tree.FPR_POINTS:
        result[f"recall_fpr{round(100*rate)}"] = tree.recall_at_fpr(y, score, rate)
    return result


def node_search(model, train_x, valid_x, x, z, train, valid, y, fold):
    """Use training paths to select nodes. Validate rules on the same path."""
    fit_path = model.tree.decision_path(model.encoder.transform(train_x)).toarray()
    val_path = model.tree.decision_path(model.encoder.transform(valid_x)).toarray()
    settings = association.association_settings()
    settings["targets"] = [("target","Serious")]
    paths = {0: []}
    structure = model.tree.tree_
    for node, left in enumerate(structure.children_left):
        if left >= 0:
            key = model.onehot_names[structure.feature[node]]
            paths[left] = paths[node] + [f"NOT ({key})"]
            paths[structure.children_right[node]] = paths[node] + [key]
    nodes, details = [], []
    hit_any = np.zeros(len(y), dtype=bool)
    for node in range(1, fit_path.shape[1]):
        fit = fit_path[:, node].astype(bool)
        test = val_path[:, node].astype(bool)
        info = dict(fold=fold, node=node, path=" AND ".join(paths[node]), leaf=model.tree.tree_.children_left[node] < 0,
                    train_groups=int(fit.sum()), test_groups=int(test.sum()),
                    test_severe=int(y[test].sum()), n_rules=0, searched=False)
        nodes.append(info)
        if fit.sum() < MIN_GROUPS:
            continue
        mask = train.accident_id.isin(train_x.index[fit]).to_numpy()
        subset = x.loc[mask].copy()
        subset["target"] = train.target.to_numpy()[mask]
        if not subset.target.eq("Serious").any():
            continue
        info["searched"] = True
        mined = association.mine_targets(subset, list(x), settings,
                                          units=train.accident_id.to_numpy()[mask])
        rules = next(iter(mined.values()))["rules"]
        info["n_rules"] = len(rules)
        if rules.empty:
            continue
        matched = flags(z, valid.accident_id.to_numpy(), rules)
        assert matched.index.equals(valid_x.index)
        for i, rule in enumerate(rules.itertuples()):
            hit = test & matched.iloc[:,i].to_numpy(dtype=bool)
            hit_any |= hit
            base = y[test].mean() if test.any() else np.nan
            rate = y[hit].mean() if hit.any() else np.nan
            details.append(dict(fold=fold,node=node,rule=rule.rule_key,train_n=rule.count_X,
                                train_lift=rule.lift,matched=int(hit.sum()),severe=int(y[hit].sum()),
                                node_rate=base,matched_rate=rate,
                                lift=rate/base if base>0 else np.nan))
    return nodes, details, hit_any


def run():
    cfg = tree.E.load_settings()
    raw, dev = tree.load_development(cfg)
    spec = next(iter(json.loads(tree.CAND_JSON.read_text())["accident"].values()))
    metrics, nodes, rules, predictions = [], [], [], []
    for fold, valid in dev.groupby("inner_fold"):
        train = dev[dev.inner_fold != fold]
        a, b = train.accident_id.to_numpy(), valid.accident_id.to_numpy()
        assert not np.intersect1d(a,b).size
        prep = tree.E.FoldPreprocessor(cfg).fit(raw.iloc[train.row_id])
        x = prep.transform(raw.iloc[train.row_id]).reset_index(drop=True)
        z = prep.transform(raw.iloc[valid.row_id]).reset_index(drop=True)
        encoder = tree.AccidentFeatures().fit(x)
        tx, vx = encoder.transform(x,a), encoder.transform(z,b)
        labels = tree.accident_target(train.target.to_numpy(),a)
        truth = tree.accident_target(valid.target.to_numpy(),b)
        assert tx.index.equals(labels.index) and vx.index.equals(truth.index)
        y = truth.eq("Serious").to_numpy(dtype=int)
        base, score, _ = tree.fit_predict(tx,labels.to_numpy(),vx,spec,cfg)
        metrics.append(dict(fold=fold,method="baseline",features=len(x.columns),
                            leaves=base.n_leaves,**scores(y,score)))
        local_nodes, local_rules, hits = node_search(base,tx,vx,x,z,train,valid,y,fold)
        nodes.extend(local_nodes)
        rules.extend(local_rules)
        pred = pd.DataFrame(dict(fold=fold,severe=y,baseline=score,node_hit=hits.astype(int)),
                            index=vx.index)
        strong = discover(x,train)["apriori"]
        selected = {field for pairs in strong.item_pairs for field,_ in pairs}
        if not selected:
            raise ValueError(f"No qualifying fields in fold {fold}")
        rng = np.random.default_rng(42+int(fold))
        choices = {"restricted": selected}
        for i in range(REPEATS):
            choices[f"random_{i}"] = set(rng.choice(list(x),len(selected),replace=False))
        for method, keep in choices.items():
            cols = [col for col in tx if col.split("=",1)[0] in keep]
            fitted, p, _ = tree.fit_predict(tx[cols],labels.to_numpy(),vx[cols],spec,cfg)
            metrics.append(dict(fold=fold,method=method,features=len(keep),leaves=fitted.n_leaves,
                                fields="|".join(sorted(keep)),**scores(y,p)))
            if method == "restricted":
                pred[method] = p
        predictions.append(pred)
        print(f"Fold {fold}: {len(selected)} fields, {len(local_rules)} node rules",flush=True)
    oof = pd.concat(predictions).sort_index().rename_axis("accident_id")
    assert oof.index.is_unique and len(oof)==dev.accident_id.nunique()
    results = pd.DataFrame(metrics)
    method = results.method.str.replace(r"random_\d+$","random",regex=True)
    summary = results.groupby(method).mean(numeric_only=True).drop(columns="fold")
    tables = {"folds":results,"summary":summary.reset_index(),"nodes":pd.DataFrame(nodes),
              "node_rules":pd.DataFrame(rules,columns=["fold","node","rule","train_n","train_lift",
                           "matched","severe","node_rate","matched_rate","lift"]),
              "oof":oof.reset_index()}
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        folder = Path(temp)/"result"
        folder.mkdir()
        for name, table in tables.items():
            table.to_csv(folder/(name+".csv"),index=False)
        folder.rename(OUT)
    print(summary.to_string())


if __name__ == "__main__":
    run()
