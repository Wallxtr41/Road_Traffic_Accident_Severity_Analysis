"""
clustering.py - Kaza profillerini bulmak icin kumeleme (chap5)
================================================================
Kumeleme ETIKETSIZ yapilir (hedef degisken kullanilmaz). Etiket sadece
SONRADAN, kumeleri yorumlamak icin kullanilir (her kumedeki Serious orani).

Yontemler:
  * K-modes      : K-means'in kategorik veri versiyonu.
                   Merkez = her degiskenin en sik degeri (mod),
                   mesafe = iki kazanin kac degiskende farkli oldugu.
                   -> TUM veri uzerinde calisir.
  * Hiyerarsik   : Agglomerative (asagidan yukari birlestirme), one-hot kodlanmis veri.
                   Benzerlik: Jaccard (ortak 0'lari saymaz) veya SMC (sayar);
                   Ward icin Oklid mesafesi. config'deki her varyant ayri calisir.
                   -> O(n^2) bellek istedigi icin ORNEKLEM uzerinde calisir.

Kume sayisi (k): silhouette katsayisi ile secilir (yuksek = iyi ayrismis kumeler);
                 en kucuk kumesi cok kucuk olan k degerleri otomatik secimde elenir.
Degerlendirme : kume x siddet chi-square testi, Cramer's V, purity / entropy,
                iki yontemin uyumu (Adjusted Rand Index).

Ciktilar: outputs/<RUN_NAME>/clustering/
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .preprocessing import SEVERITY_ORIGINAL, TARGET, ProcessedData
from .utils import (COLORS, cramers_v, header, log, save_fig, save_table, save_text, select_features,
                    set_plot_style)


def _encode(Xcat: pd.DataFrame) -> np.ndarray:
    """Her kategoriyi bir tam sayiya cevirir (K-modes ve Hamming mesafesi icin)."""
    return np.column_stack([pd.factorize(Xcat[c])[0] for c in Xcat.columns])


# -----------------------------------------------------------------------------
# K-modes
# -----------------------------------------------------------------------------
def run_kmodes(codes, k_range, params, sil_idx, random_state):
    from kmodes.kmodes import KModes
    rows, labels_by_k = [], {}
    for k in k_range:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km = KModes(n_clusters=k, init=params.get("init", "Huang"), n_init=params.get("n_init", 5),
                        max_iter=params.get("max_iter", 100), random_state=random_state, n_jobs=1, verbose=0)
            labels = km.fit_predict(codes)
        labels_by_k[k] = labels
        # Silhouette: Hamming mesafesi = farkli degisken sayisi / degisken sayisi (K-modes mesafesiyle ayni)
        sil = silhouette_score(codes[sil_idx], labels[sil_idx], metric="hamming") \
            if len(np.unique(labels[sil_idx])) > 1 else np.nan
        sizes = np.bincount(labels, minlength=k)
        rows.append({"method": "K-modes", "k": k, "silhouette": sil, "cost_(total_mismatches)": km.cost_,
                     "largest_cluster_share": sizes.max() / sizes.sum(), "smallest_cluster_n": int(sizes.min())})
        log(f"    K-modes k={k}: silhouette={sil:.3f}, cost={km.cost_:,.0f}, sizes={sizes.tolist()}")
    return pd.DataFrame(rows), labels_by_k


# -----------------------------------------------------------------------------
# Hiyerarsik kumeleme
# -----------------------------------------------------------------------------
def run_hierarchical(Xcat_sample: pd.DataFrame, k_range, similarity: str, method: str):
    onehot = pd.get_dummies(Xcat_sample).values.astype(bool)
    # scipy: 'jaccard' -> 1 - Jaccard benzerligi; 'hamming' (bool) -> 1 - SMC; 'euclidean' -> Ward icin
    metrics = {"jaccard": "jaccard", "smc": "hamming", "euclidean": "euclidean"}
    if similarity not in metrics:
        raise ValueError(f"Bilinmeyen similarity: {similarity} (secenekler: {list(metrics)})")
    if method == "ward" and similarity != "euclidean":
        raise ValueError("Ward linkage sadece similarity='euclidean' ile kullanilabilir.")
    D = pdist(onehot.astype(float) if similarity == "euclidean" else onehot, metric=metrics[similarity])
    Z = linkage(D, method=method)
    Dsq = squareform(D)
    rows, labels_by_k = [], {}
    label = {"jaccard": "Jaccard", "smc": "SMC", "euclidean": "Euclidean"}[similarity]
    name = f"Hierarchical ({label}, {method})"
    for k in k_range:
        labels = fcluster(Z, t=k, criterion="maxclust") - 1
        labels_by_k[k] = labels
        n_found = len(np.unique(labels))
        sil = silhouette_score(Dsq, labels, metric="precomputed") if n_found > 1 else np.nan
        sizes = np.bincount(labels)
        rows.append({"method": name, "k": k, "silhouette": sil, "clusters_found": n_found,
                     "largest_cluster_share": sizes.max() / sizes.sum(), "smallest_cluster_n": int(sizes.min())})
        log(f"    {name} k={k}: silhouette={sil:.3f}, sizes={sorted(sizes.tolist(), reverse=True)}")
    return pd.DataFrame(rows), labels_by_k, Z, name


# -----------------------------------------------------------------------------
# Kume profilleri
# -----------------------------------------------------------------------------
def profile_clusters(df: pd.DataFrame, labels, feats, positive_class, n_features=6) -> tuple[pd.DataFrame, str]:
    """Her kume icin: boyut, Serious orani, lift ve kumeyi en iyi tanimlayan ozellikler.
    'Ayirt edici ozellik' = kume icindeki payi ile genel payi arasindaki fark en buyuk olan kategori."""
    labels = np.asarray(labels)
    overall_rate = (df[TARGET] == positive_class).mean()
    overall_fatal = (df[SEVERITY_ORIGINAL] == "Fatal injury").mean()
    overall_share = {f: df[f].value_counts(normalize=True) for f in feats}
    rows, text = [], []
    for c in sorted(np.unique(labels)):
        sub = df[labels == c]
        rate = (sub[TARGET] == positive_class).mean()
        fatal = (sub[SEVERITY_ORIGINAL] == "Fatal injury").mean()
        traits = []
        for f in feats:
            share_in = sub[f].value_counts(normalize=True)
            diff = (share_in - overall_share[f].reindex(share_in.index)).dropna()
            v = diff.idxmax()
            traits.append((diff.max(), f, v, share_in[v], overall_share[f][v]))
        traits.sort(reverse=True)
        top = traits[:n_features]
        row = {"cluster": int(c), "n": len(sub), "share_%": round(len(sub) / len(df) * 100, 1),
               f"{positive_class}_rate_%": round(rate * 100, 1), "lift_vs_overall": round(rate / overall_rate, 2),
               "fatal_rate_%": round(fatal * 100, 2)}
        for i, (_, f, v, si, so) in enumerate(top, 1):
            row[f"trait_{i}"] = f"{f} = {v} ({si:.0%} vs {so:.0%} overall)"
        rows.append(row)
        text.append(f"Cluster {c}: n = {len(sub):,} ({len(sub) / len(df):.1%}) | {positive_class} rate = {rate:.1%} "
                    f"(lift {rate / overall_rate:.2f}) | fatal rate = {fatal:.2%}")
        text += [f"    - {f} = {v}: {si:.0%} in cluster vs {so:.0%} overall" for _, f, v, si, so in top]
    return pd.DataFrame(rows), "\n".join(text)


def external_validity(df, labels, positive_class) -> dict:
    """Kumeler siddetle iliskili mi? (etiket sadece burada kullanilir)"""
    labels = pd.Series(np.asarray(labels), index=df.index, name="cluster")
    v, p, dof = cramers_v(labels, df[TARGET])
    ct = pd.crosstab(labels, df[TARGET])
    purity = ct.max(axis=1).sum() / ct.values.sum()
    pk = ct.div(ct.sum(axis=1), axis=0)
    ent = -(pk * np.log2(pk.where(pk > 0, 1))).sum(axis=1)
    weighted_entropy = (ent * ct.sum(axis=1) / ct.values.sum()).sum()
    p0 = df[TARGET].value_counts(normalize=True)
    base_entropy = -(p0 * np.log2(p0)).sum()
    return {"chi2_p_value": p, "cramers_v": v, "dof": dof, "purity": purity,
            "majority_class_share (purity baseline)": p0.max(),
            "weighted_entropy": weighted_entropy, "target_entropy_without_clusters": base_entropy}


# -----------------------------------------------------------------------------
# Ana fonksiyon
# -----------------------------------------------------------------------------
def run_clustering(data: ProcessedData, settings: dict, positive_class: str, random_state: int, out_dir) -> dict:
    header("CLUSTERING - K-modes vs hierarchical")
    set_plot_style()
    rng = np.random.default_rng(random_state)
    feats = select_features(data.feature_cols, settings.get("features"), where="CLUSTERING")
    df = data.df
    Xcat = df[feats].astype(str)
    codes = _encode(Xcat)
    n = len(df)
    k_range = list(settings["k_range"])
    sil_idx = rng.choice(n, size=min(settings.get("silhouette_sample_size", 3000), n), replace=False)
    log(f"Features used ({len(feats)}): {', '.join(feats)}\nRows: {n:,} | k range: {k_range}")

    min_share = settings.get("min_cluster_share", 0.0)

    # --- K-modes ---
    log("  K-modes (all rows):")
    km_table, km_labels = run_kmodes(codes, k_range, settings.get("kmodes", {}), sil_idx, random_state)
    km_table["eligible_for_auto_k"] = km_table["smallest_cluster_n"] >= min_share * n
    k_final, how = _choose_k(km_table, settings.get("k_final"), min_share)
    log(f"  -> K-modes final k = {k_final} ({how})")
    tables = [km_table]
    results = {"k_final": k_final, "kmodes_labels": km_labels[k_final], "features": feats}

    # --- Hiyerarsik ---
    h = settings.get("hierarchical", {})
    hier = {}
    if h.get("enabled", True):
        h_idx = np.sort(rng.choice(n, size=min(h.get("sample_size", 3000), n), replace=False))
        for var in h.get("variants", [{"similarity": "jaccard", "linkage": "average"}]):
            sim, meth = var["similarity"], var["linkage"]
            log(f"  Hierarchical clustering on a sample of {len(h_idx):,} rows ({sim}, {meth}):")
            table, labels_by_k, Z, name = run_hierarchical(Xcat.iloc[h_idx], k_range, sim, meth)
            table["eligible_for_auto_k"] = table["smallest_cluster_n"] >= min_share * len(h_idx)
            tables.append(table)
            hier[f"{sim}_{meth}"] = {"labels": labels_by_k, "Z": Z, "name": name}
        results["hier_sample_idx"] = h_idx

    sil_table = pd.concat(tables, ignore_index=True)
    save_table(sil_table.round(4), out_dir / "silhouette_by_k.csv")

    # --- Profiller ve dis gecerlilik ---
    summary = [f"Chosen k = {k_final} ({how})",
               "Silhouette guide: > 0.5 strong, 0.25-0.5 weak, < 0.25 no substantial cluster structure.", ""]
    prof, text = profile_clusters(df, km_labels[k_final], feats, positive_class, settings.get("n_profile_features", 6))
    save_table(prof, out_dir / "cluster_profiles_kmodes.csv")
    ev = external_validity(df, km_labels[k_final], positive_class)
    summary += [f"K-MODES (k={k_final}, all {n:,} rows)", text, "",
                "Is cluster membership related to severity? (label used only here)",
                *[f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}" for k, v in ev.items()], ""]
    ext_rows = [{"method": "K-modes", **ev}]

    if hier:
        h_idx = results["hier_sample_idx"]
        df_s = df.iloc[h_idx]
        for key, hres in hier.items():
            lab = hres["labels"][k_final]
            prof_h, text_h = profile_clusters(df_s, lab, feats, positive_class, settings.get("n_profile_features", 6))
            save_table(prof_h, out_dir / f"cluster_profiles_hierarchical_{key}.csv")
            ev_h = external_validity(df_s, lab, positive_class)
            ari = adjusted_rand_score(km_labels[k_final][h_idx], lab)
            ext_rows.append({"method": hres["name"], **ev_h, "ARI_vs_kmodes": ari})
            summary += [f"{hres['name'].upper()} (k={k_final}, sample of {len(h_idx):,})", text_h, "",
                        *[f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}" for k, v in ev_h.items()],
                        f"  Agreement with K-modes (Adjusted Rand Index, 0 = random, 1 = identical): {ari:.3f}", ""]
        for key, hres in hier.items():
            _plot_dendrogram(hres, out_dir / "figures" / f"dendrogram_{key}.png")

    save_table(pd.DataFrame(ext_rows).round(4), out_dir / "cluster_validity.csv")
    pd.DataFrame({"row": np.arange(n), "kmodes_cluster": km_labels[k_final]}).to_csv(
        out_dir / "cluster_labels_kmodes.csv", index=False)

    _plot_silhouette(sil_table, k_final, out_dir / "figures" / "silhouette_by_k.png")
    _plot_elbow(km_table, k_final, out_dir / "figures" / "kmodes_elbow.png")
    _plot_rates(prof, positive_class, (df[TARGET] == positive_class).mean(), f"K-modes (k={k_final})",
                out_dir / "figures" / "serious_rate_by_cluster_kmodes.png")

    text = "\n".join(summary)
    save_text(text, out_dir / "clustering_summary.txt")
    log("\n" + text)
    results["silhouette"] = sil_table
    results["profiles"] = prof
    return results


def _choose_k(table, k_fixed, min_share):
    if k_fixed:
        return int(k_fixed), "set in config"
    ok = table[table["eligible_for_auto_k"]]
    if ok.empty:
        return int(table.loc[table["silhouette"].idxmax(), "k"]), \
            "highest silhouette; WARNING: every k has a cluster below min_cluster_share"
    return int(ok.loc[ok["silhouette"].idxmax(), "k"]), \
        f"highest silhouette among k with all clusters >= {min_share:.0%} of rows"


# -----------------------------------------------------------------------------
# Grafikler
# -----------------------------------------------------------------------------
def _plot_silhouette(tab, k_final, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for i, (method, g) in enumerate(tab.groupby("method", sort=False)):
        color = COLORS["series"][i]
        ax.plot(g["k"], g["silhouette"], color=color, label=method)
        ok = g["eligible_for_auto_k"].astype(bool)
        ax.scatter(g.loc[ok, "k"], g.loc[ok, "silhouette"], color=color, s=36, zorder=3)
        ax.scatter(g.loc[~ok, "k"], g.loc[~ok, "silhouette"], facecolor="white", edgecolor=color, s=36,
                   linewidth=1.5, zorder=3)
    ax.axvline(k_final, color=COLORS["neutral"], ls=":", lw=1)
    ax.text(k_final, ax.get_ylim()[1], f" chosen k = {k_final}", va="top", fontsize=8, color=COLORS["muted"])
    ax.set(xlabel="Number of clusters (k)", ylabel="Average silhouette", title="Choosing k with the silhouette")
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, -0.03, "Hollow markers: degenerate solution (a cluster smaller than min_cluster_share of rows); "
             "a high silhouette there is misleading.", fontsize=7.5, color=COLORS["muted"])
    save_fig(fig, path)


def _plot_elbow(km_table, k_final, path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(km_table["k"], km_table["cost_(total_mismatches)"], marker="o", color=COLORS["series"][0])
    ax.axvline(k_final, color=COLORS["neutral"], ls=":", lw=1)
    ax.set(xlabel="Number of clusters (k)", ylabel="K-modes cost (total mismatches)",
           title="Elbow plot - K-modes")
    save_fig(fig, path)


def _plot_rates(prof, positive_class, overall, title, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    col = f"{positive_class}_rate_%"
    x = prof["cluster"].astype(str)
    ax.bar(x, prof[col], color=COLORS["series"][1], width=0.6)
    ax.axhline(overall * 100, color=COLORS["text"], ls="--", lw=1)
    ax.text(len(prof) - 0.5, overall * 100, f"overall {overall:.1%}", ha="right", va="bottom", fontsize=8)
    for i, (r, nn) in enumerate(zip(prof[col], prof["n"])):
        ax.text(i, r * 0.5, f"{r:.1f}%\nn={nn:,}", ha="center", va="center", fontsize=8, color=COLORS["text"])
    ax.set(xlabel="Cluster", ylabel=f"{positive_class} accidents (%)", title=f"{positive_class} rate per cluster - {title}")
    ax.set_ylim(0, max(prof[col].max(), overall * 100) * 1.3)
    ax.grid(axis="x", visible=False)
    save_fig(fig, path)


def _plot_dendrogram(hres, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(hres["Z"], truncate_mode="lastp", p=30, ax=ax, color_threshold=0,
               above_threshold_color=COLORS["series"][0], leaf_font_size=7)
    ax.set(title=f"Dendrogram (last 30 merges) - {hres['name']}", xlabel="Cluster (size)", ylabel="Distance")
    ax.grid(axis="x", visible=False)
    save_fig(fig, path)
