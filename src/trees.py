"""
trees.py - Karar agaci modelleri
================================
Uc model ayni arayuzu kullanir (fit / predict_proba / rules / feature_importance):

  * CartModel       : scikit-learn DecisionTreeClassifier (CART).
                      Kategorik degiskenler one-hot kodlanir, her dugum IKIYE bolunur.
                      Kriter: "gini" veya "entropy". Post-pruning: ccp_alpha.
  * C45Model        : Bu proje icin yazilmis C4.5 tarzi agac.
                      - Bolme olcutu: GAIN RATIO (chap3)
                      - Kategorik degiskende COK YOLLU bolme (her kategori ayri dal)
                      - C4.5 sezgisi: once ortalama ustu Information Gain'e sahip
                        degiskenler secilir, aralarindan en yuksek Gain Ratio kazanir
                      - Pre-pruning: max_depth, min_samples_leaf, min_gain_ratio
                      - Post-pruning (istege bagli): C4.5'in pessimistic error pruning'i
                        (pruning_cf; C4.5 varsayilani 0.25, None = kapali)
                      NOT: Gercek C5.0 (boosting, winnowing) R'daki C50 paketindedir;
                      bu sinif C4.5'in temel fikirlerini (gain ratio, cok yollu bolme,
                      pessimistic pruning) gostermek icin yazildi. Subtree raising yoktur.
  * MajorityBaseline: Her kaza icin cogunluk sinifini tahmin eden referans model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def balanced_class_weights(y: pd.Series) -> dict:
    """sklearn'deki class_weight='balanced' ile ayni formul: n / (k * n_c)."""
    counts = y.value_counts()
    return {c: len(y) / (len(counts) * n) for c, n in counts.items()}


def _format_conditions(conds: list[tuple[str, str, str]]) -> str:
    """[(feature, op, value)] -> okunabilir kural metni. Ayni ozellik icin
    birden fazla '!=' kosulu 'not in {...}' olarak birlestirilir."""
    eq, neq, order = {}, {}, []
    for f, op, v in conds:
        if f not in order:
            order.append(f)
        if op == "=":
            eq[f] = v
        else:
            neq.setdefault(f, []).append(v)
    parts = []
    for f in order:
        if f in eq:
            parts.append(f"{f} = {eq[f]}")
        elif len(neq[f]) == 1:
            parts.append(f"{f} != {neq[f][0]}")
        else:
            parts.append(f"{f} not in {{{', '.join(neq[f])}}}")
    return " AND ".join(parts) if parts else "(all records)"


# =============================================================================
# CART (scikit-learn)
# =============================================================================
class CartModel:
    def __init__(self, criterion="gini", max_depth=None, min_samples_leaf=1, min_samples_split=2, ccp_alpha=0.0,
                 class_weight=None, random_state=42):
        self.params = dict(criterion=criterion, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                           min_samples_split=min_samples_split, ccp_alpha=ccp_alpha, class_weight=class_weight,
                           random_state=random_state)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        Xe = self.encoder.fit_transform(X)
        # Her one-hot sutunun hangi (ozellik, kategori) ciftine karsilik geldigi
        self.onehot_pairs = [(f, str(v)) for f, cats in zip(X.columns, self.encoder.categories_) for v in cats]
        self.onehot_names = [f"{f}={v}" for f, v in self.onehot_pairs]
        self.tree = DecisionTreeClassifier(**self.params).fit(Xe, y)
        self.classes_ = self.tree.classes_
        self._train_leaves = self.tree.apply(Xe)
        self._train_y = np.asarray(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.tree.predict_proba(self.encoder.transform(X))

    @property
    def depth(self) -> int:
        return int(self.tree.get_depth())

    @property
    def n_leaves(self) -> int:
        return int(self.tree.get_n_leaves())

    def feature_importance(self) -> pd.Series:
        imp = pd.Series(self.tree.feature_importances_, index=[f for f, _ in self.onehot_pairs])
        return imp.groupby(level=0).sum().sort_values(ascending=False)

    def rules(self, positive_class: str) -> pd.DataFrame:
        """Her yaprak = bir kural. Oranlar, egitim verisindeki GERCEK (agirliksiz) oranlardir."""
        t = self.tree.tree_
        rows = []

        def walk(node, conds):
            if t.children_left[node] == -1:  # yaprak
                mask = self._train_leaves == node
                n = int(mask.sum())
                rate = float((self._train_y[mask] == positive_class).mean()) if n else np.nan
                pred = self.classes_[int(np.argmax(t.value[node][0]))]
                rows.append({"rule": _format_conditions(conds), "n_conditions": len({c[0] for c in conds}),
                             "support_n": n, f"{positive_class}_rate": rate, "predicted": pred})
                return
            f, v = self.onehot_pairs[t.feature[node]]
            walk(t.children_left[node], conds + [(f, "!=", v)])   # one-hot <= 0.5 -> kategori degil
            walk(t.children_right[node], conds + [(f, "=", v)])   # one-hot > 0.5  -> kategori bu

        walk(0, [])
        return pd.DataFrame(rows)


# =============================================================================
# C4.5 tarzi agac (Gain Ratio, cok yollu bolme)
# =============================================================================
class C45Model:
    def __init__(self, max_depth=5, min_samples_leaf=20, min_gain_ratio=0.01, class_weight=None,
                 pruning_cf=None, allowed_roots=None, feature_graph=None, random_state=None):
        """allowed_roots / feature_graph (istege bagli, varsayilan None = kisit yok):
        kok dugumde sadece allowed_roots'taki ozellikler; alt dugumlerde sadece yoldaki ozelliklerden birinin
        feature_graph komsusu olan ozellikler ({ozellik: {komsu ozellikler}}) bolme adayi olur."""
        self.max_depth = max_depth if max_depth is not None else 10 ** 6
        self.min_samples_leaf = min_samples_leaf
        self.min_gain_ratio = min_gain_ratio
        self.class_weight = class_weight
        if pruning_cf is not None and not 0 < pruning_cf < 1:
            raise ValueError(f"pruning_cf 0 ile 1 arasinda olmali (C4.5 varsayilani 0.25), verilen: {pruning_cf}")
        self.pruning_cf = pruning_cf
        self.allowed_roots = allowed_roots
        self.feature_graph = feature_graph

    # ---- yardimcilar ----
    @staticmethod
    def _entropy(counts: np.ndarray) -> np.ndarray:
        """Satir bazinda entropi (counts: [..., K])."""
        tot = counts.sum(axis=-1, keepdims=True)
        p = np.divide(counts, tot, out=np.zeros_like(counts, dtype=float), where=tot > 0)
        logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
        return -(p * logp).sum(axis=-1)

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            pd.Categorical(X[f].astype(str), categories=self.categories[f]).codes for f in self.features
        ]).astype(int)

    # ---- egitim ----
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.features = list(X.columns)
        self.categories = {f: sorted(X[f].astype(str).unique()) for f in self.features}
        self.classes_ = np.array(sorted(pd.unique(y)))
        self._K = len(self.classes_)
        codes = self._encode(X)
        yi = np.searchsorted(self.classes_, np.asarray(y))
        if self.class_weight == "balanced":
            cw = balanced_class_weights(pd.Series(np.asarray(y)))
        elif isinstance(self.class_weight, dict):
            missing = [str(c) for c in self.classes_ if c not in self.class_weight]
            if missing:
                raise ValueError(f"class_weight sozlugunde bu sinif(lar) yok: {missing}. "
                                 f"Siniflar: {[str(c) for c in self.classes_]}, verilen: {self.class_weight}")
            cw = self.class_weight
        else:
            cw = {c: 1.0 for c in self.classes_}
        w = np.array([cw[c] for c in self.classes_])[yi]
        pos = {f: j for j, f in enumerate(self.features)}
        self._roots = None if self.allowed_roots is None else {pos[f] for f in self.allowed_roots if f in pos}
        self._graph = None if self.feature_graph is None else {
            pos[f]: {pos[g] for g in nb if g in pos} for f, nb in self.feature_graph.items() if f in pos}
        self._codes, self._yi, self._w = codes, yi, w
        self.root = self._build(np.arange(len(yi)), depth=0, used=frozenset())
        total_w = self._w.sum()
        del self._codes, self._yi, self._w
        if self.pruning_cf is not None:
            self._z = norm.ppf(1 - self.pruning_cf)
            self._prune(self.root)
        # Degisken onemi budanmis (son) agactaki bolmelerden hesaplanir
        imp = np.zeros(len(self.features))
        for node in self._iter_nodes():
            if node["children"] is not None:
                imp[node["feature"]] += node["wsum"] / total_w * node["gain"]
        tot = imp.sum()
        self._importance = pd.Series(imp / tot if tot > 0 else imp, index=self.features)
        return self

    def _allowed(self, j: int, used: frozenset) -> bool:
        """Kisit yoksa her ozellik aday. Kokte allowed_roots; altta yoldaki bir ozelligin graf komsulari."""
        if not used:
            return self._roots is None or j in self._roots
        if self._graph is None:
            return True
        return any(j in self._graph.get(u, ()) for u in used)

    def _leaf(self, idx, proba=None):
        raw = np.bincount(self._yi[idx], minlength=self._K)
        wc = np.bincount(self._yi[idx], weights=self._w[idx], minlength=self._K)
        if proba is None:
            proba = wc / wc.sum()
        return {"n": len(idx), "counts": raw, "wcounts": wc, "wsum": wc.sum(), "proba": proba, "children": None}

    # ---- budama (pessimistic error pruning, C4.5) ----
    def _estimated_errors(self, node) -> float:
        """Dugum yaprak olsaydi beklenen hata sayisi: N * U_CF(E, N).
        U_CF: gozlenen hata oraninin binom ust guven siniri (normal yaklasim, Quinlan 1993).
        Sayimlar class_weight'li (agacin egitildigi agirliklarla tutarli)."""
        n = node["wsum"]
        if n <= 0:
            return 0.0
        e = n - node["wcounts"][int(np.argmax(node["proba"]))]   # dugumun tahminine gore hatalar
        f, z = e / n, self._z
        upper = (f + z * z / (2 * n) + z * np.sqrt(f / n - f * f / n + z * z / (4 * n * n))) / (1 + z * z / n)
        return n * upper

    def _prune(self, node) -> float:
        """Asagidan yukari: alt agacin tahmini hatasi, dugumu yapraga cevirmenin hatasindan
        kucuk degilse alt agac budanir. Doner: dugumun (budandiktan sonraki) tahmini hatasi."""
        leaf_err = self._estimated_errors(node)
        if node["children"] is None:
            return leaf_err
        subtree_err = sum(self._prune(child) for child in node["children"].values())
        if leaf_err <= subtree_err + 1e-9:
            node["children"] = None
            node.pop("feature", None)
            return leaf_err
        return subtree_err

    def _iter_nodes(self, node=None):
        node = self.root if node is None else node
        yield node
        for child in (node["children"] or {}).values():
            yield from self._iter_nodes(child)

    def _build(self, idx, depth, used):
        node = self._leaf(idx)
        K = self._K
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf or node["proba"].max() >= 1.0:
            return node
        yi, w = self._yi[idx], self._w[idx]
        parent_w = np.bincount(yi, weights=w, minlength=K)
        W = parent_w.sum()
        H = self._entropy(parent_w)

        candidates = []  # (j, gain, gain_ratio)
        for j, f in enumerate(self.features):
            if j in used:            # C4.5: kategorik degisken bir dalda bir kez kullanilir
                continue
            if not self._allowed(j, used):
                continue
            c = self._codes[idx, j]
            ncat = len(self.categories[f])
            tab = np.bincount(c * K + yi, weights=w, minlength=ncat * K).reshape(ncat, K)
            raw_n = np.bincount(c, minlength=ncat)
            if (raw_n >= self.min_samples_leaf).sum() < 2:   # en az 2 anlamli dal olmali
                continue
            Wv = tab.sum(axis=1)
            nz = Wv > 0
            frac = Wv[nz] / W
            gain = H - (frac * self._entropy(tab[nz])).sum()      # Information Gain
            split_info = -(frac * np.log2(frac)).sum()            # Split Information
            if split_info <= 1e-12:
                continue
            candidates.append((j, gain, gain / split_info))       # Gain Ratio
        if not candidates:
            return node
        avg_gain = np.mean([g for _, g, _ in candidates])
        eligible = [cnd for cnd in candidates if cnd[1] >= avg_gain - 1e-12]
        j, gain, gr = max(eligible, key=lambda t: t[2])
        if gr < self.min_gain_ratio or gain <= 0:
            return node

        node["feature"] = j
        node["gain_ratio"] = gr
        node["gain"] = gain
        children = {}
        col = self._codes[idx, j]
        for v in np.unique(col):
            cidx = idx[col == v]
            if len(cidx) < self.min_samples_leaf:
                children[int(v)] = self._leaf(cidx, proba=node["proba"])  # kucuk dal: ebeveynin dagilimi
            else:
                children[int(v)] = self._build(cidx, depth + 1, used | {j})
        node["children"] = children
        return node

    # ---- tahmin ----
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        codes = self._encode(X)
        out = np.zeros((len(X), self._K))

        def go(node, idx):
            if node["children"] is None:
                out[idx] = node["proba"]
                return
            vals = codes[idx, node["feature"]]
            handled = np.zeros(len(idx), dtype=bool)
            for v, child in node["children"].items():
                m = vals == v
                if m.any():
                    go(child, idx[m])
                    handled |= m
            out[idx[~handled]] = node["proba"]  # egitimde gorulmemis kategori -> ebeveynin dagilimi

        go(self.root, np.arange(len(X)))
        return out

    # ---- yorumlama ----
    def _iter_leaves(self, node=None, conds=(), depth=0):
        node = self.root if node is None else node
        if node["children"] is None:
            yield node, list(conds), depth
            return
        f = self.features[node["feature"]]
        for v, child in node["children"].items():
            yield from self._iter_leaves(child, conds + ((f, "=", self.categories[f][v]),), depth + 1)

    @property
    def depth(self) -> int:
        return max(d for _, _, d in self._iter_leaves())

    @property
    def n_leaves(self) -> int:
        return sum(1 for _ in self._iter_leaves())

    def feature_importance(self) -> pd.Series:
        return self._importance.sort_values(ascending=False)

    def rules(self, positive_class: str) -> pd.DataFrame:
        pos = int(np.searchsorted(self.classes_, positive_class)) if positive_class in self.classes_ else None
        rows = []
        for node, conds, _ in self._iter_leaves():
            n = node["n"]
            rate = node["counts"][pos] / n if (pos is not None and n) else np.nan
            rows.append({"rule": _format_conditions(conds), "n_conditions": len(conds), "support_n": n,
                         f"{positive_class}_rate": rate,
                         "predicted": self.classes_[int(np.argmax(node["proba"]))]})
        return pd.DataFrame(rows)


# =============================================================================
# Referans model
# =============================================================================
class MajorityBaseline:
    """Herkese ayni olasiligi (egitimdeki sinif oranlarini) verir -> cogunluk sinifi tahmini.
    'Hicbir sey ogrenmeyen model' ne kadar skor aliyor? sorusunun cevabi."""

    def __init__(self, **_):
        pass

    def fit(self, X, y):
        vc = pd.Series(np.asarray(y)).value_counts(normalize=True)
        self.classes_ = np.array(sorted(vc.index))
        self._p = vc.reindex(self.classes_).values
        return self

    def predict_proba(self, X):
        return np.tile(self._p, (len(X), 1))

    depth = 0
    n_leaves = 1

    def feature_importance(self):
        return pd.Series(dtype=float)

    def rules(self, positive_class):
        return pd.DataFrame()


def make_model(spec: dict, class_weight=None, random_state=42):
    """config.CLASSIFICATION['models'] icindeki bir sozlukten model olusturur."""
    algo = spec.get("algorithm", "cart")
    if algo == "cart":
        return CartModel(criterion=spec.get("criterion", "gini"), max_depth=spec.get("max_depth"),
                         min_samples_leaf=spec.get("min_samples_leaf", 1),
                         min_samples_split=spec.get("min_samples_split", 2), ccp_alpha=spec.get("ccp_alpha", 0.0),
                         class_weight=class_weight, random_state=random_state)
    if algo == "c45":
        return C45Model(max_depth=spec.get("max_depth", 5), min_samples_leaf=spec.get("min_samples_leaf", 20),
                        min_gain_ratio=spec.get("min_gain_ratio", 0.01), class_weight=class_weight,
                        pruning_cf=spec.get("pruning_cf"))
    if algo == "baseline":
        return MajorityBaseline()
    raise ValueError(f"Bilinmeyen algoritma: {algo} (secenekler: 'cart', 'c45', 'baseline')")
