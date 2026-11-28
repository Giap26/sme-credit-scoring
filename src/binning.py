"""Chia nhóm biến cho scorecard: fine classing theo phân vị, sau đó gộp nhóm
(coarse classing) theo các ràng buộc

- tỷ lệ xấu đơn điệu theo chiều của biến,
- mỗi nhóm chiếm tối thiểu `min_share` số quan sát,
- tối đa `max_bins` nhóm (gộp hai nhóm kề nhau có tỷ lệ xấu gần nhau nhất).

WOE_i = ln(%tốt_i / %xấu_i),  IV = Σ (%tốt_i − %xấu_i) × WOE_i
"""
import numpy as np
import pandas as pd


def _stats(x, y, edges):
    b = pd.cut(x, edges, include_lowest=True, labels=False)
    g = pd.DataFrame({"b": b, "y": y}).groupby("b")["y"].agg(["count", "sum"])
    return g.reindex(range(len(edges) - 1), fill_value=0)


def _merge(edges, i):
    """Gộp nhóm i và i+1 (bỏ mốc cắt giữa hai nhóm)."""
    return edges[: i + 1] + edges[i + 2:]


def coarse_bins(x, y, n_fine=10, min_share=0.05, max_bins=4):
    x, y = pd.Series(x).astype(float), pd.Series(y).astype(int)
    q = np.unique(np.nanquantile(x, np.linspace(0, 1, n_fine + 1)))
    edges = [-np.inf] + list(q[1:-1]) + [np.inf]
    if len(edges) < 3:
        return [-np.inf, np.inf]
    direction = np.sign(pd.Series(x).corr(y, method="spearman")) or 1.0
    min_n = max(1, int(np.ceil(min_share * len(x))))

    while len(edges) > 2:
        s = _stats(x, y, edges)
        rate = (s["sum"] / s["count"].replace(0, np.nan)).fillna(0).values
        # 1) nhóm quá nhỏ: gộp với nhóm kề có tỷ lệ xấu gần hơn
        small = np.where(s["count"].values < min_n)[0]
        if len(small):
            i = small[0]
            if i == 0:
                edges = _merge(edges, 0)
            elif i == len(rate) - 1:
                edges = _merge(edges, i - 1)
            else:
                j = i - 1 if abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1]) else i
                edges = _merge(edges, j)
            continue
        # 2) vi phạm đơn điệu: gộp cặp vi phạm có chênh lệch nhỏ nhất
        diff = np.diff(rate) * direction
        bad = np.where(diff < 0)[0]
        if len(bad):
            i = bad[np.argmin(np.abs(diff[bad]))]
            edges = _merge(edges, i)
            continue
        # 3) quá nhiều nhóm: gộp cặp kề nhau có tỷ lệ xấu gần nhau nhất
        if len(edges) - 1 > max_bins:
            edges = _merge(edges, int(np.argmin(np.abs(np.diff(rate)))))
            continue
        break
    return edges


def woe_table(x, y, edges, smooth=0.5):
    s = _stats(pd.Series(x).astype(float), pd.Series(y).astype(int), edges)
    bad = s["sum"].astype(float)
    good = (s["count"] - s["sum"]).astype(float)
    bad, good = bad.replace(0, smooth), good.replace(0, smooth)
    pg, pb = good / good.sum(), bad / bad.sum()
    out = pd.DataFrame({
        "Nhóm": [f"({edges[i]:.4g}, {edges[i + 1]:.4g}]" for i in range(len(edges) - 1)],
        "Số KH": s["count"].values,
        "Số KH xấu": s["sum"].values,
        "Tỷ lệ xấu": (s["sum"] / s["count"].replace(0, np.nan)).values,
        "WOE": np.log(pg / pb).values,
    })
    out["IV"] = ((pg - pb) * np.log(pg / pb)).values
    return out


def fit_binning(X, y, features, iv_min=0.3, corr_max=0.7, **kw):
    """Chia nhóm + tính WOE/IV cho từng biến, chọn biến có IV > iv_min,
    loại biến tương quan cao (|r| > corr_max trên giá trị WOE), ưu tiên IV lớn hơn."""
    spec = {}
    for c in features:
        e = coarse_bins(X[c], y, **kw)
        t = woe_table(X[c], y, e)
        spec[c] = {"edges": e, "woe": t["WOE"].tolist(), "iv": float(t["IV"].sum())}
    ranked = sorted((c for c in features if spec[c]["iv"] > iv_min and len(spec[c]["edges"]) > 2),
                    key=lambda c: -spec[c]["iv"])
    W = transform(X, {c: spec[c] for c in ranked})
    selected = []
    for c in ranked:
        if all(abs(np.corrcoef(W[f"{c}_woe"], W[f"{s}_woe"])[0, 1]) <= corr_max for s in selected):
            selected.append(c)
    return {c: spec[c] for c in selected}, spec


def transform(X, spec):
    out = {}
    for c, s in spec.items():
        idx = pd.cut(X[c].astype(float), s["edges"], include_lowest=True, labels=False)
        out[f"{c}_woe"] = np.asarray(s["woe"])[idx.astype(int)]
    return pd.DataFrame(out, index=X.index)
