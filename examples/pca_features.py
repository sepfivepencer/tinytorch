"""PCA (via SVD) of wake-word features: raw MFCCs vs what the DS-CNN learned.

    python examples/pca_features.py

Projects the test set to 2-D twice: the flattened, normalised MFCCs (980 numbers per
clip) and the network's 64-number embedding (the output of global average pooling,
just before the classifier). Writes docs/img/kws_pca.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tinytorch import Tensor, kws, linalg, nn, no_grad

ROOT = Path(__file__).resolve().parents[1]
SHOW = ("yes", "no", "_silence_")  # coloured; every other class is drawn in light grey


def embed(net: nn.Sequential, x: np.ndarray) -> np.ndarray:
    net.eval()
    stop = next(i for i in range(len(net)) if isinstance(net[i], nn.GlobalAvgPool1d))
    out = []
    with no_grad():
        for s in range(0, len(x), 1000):
            h = Tensor(x[s : s + 1000])
            for i in range(stop + 1):
                h = net[i](h)
            out.append(h.data)
    return np.concatenate(out)


def main() -> None:
    import _style
    import matplotlib.pyplot as plt

    model = kws.KWSModel.load(ROOT / "models" / "kws_dscnn.npz")
    z = np.load(sorted((ROOT / "data").glob("kws_features_aug*_mfcc*.npz"))[0])
    x, y = model.norm(z["x_test"][0]), z["y_test"]
    views = {
        "raw MFCCs (980-D)": x.reshape(len(x), -1),
        "DS-CNN embedding (64-D)": embed(model.net, x),
    }
    _style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    stats = {}
    for ax, (title, feats) in zip(axes, views.items(), strict=True):
        pca = linalg.PCA(2).fit(feats)
        p = pca.transform(feats)
        ratio = pca.explained_variance_ratio
        stats[title] = ratio.tolist()
        rest = ~np.isin(y, [kws.LABELS.index(w) for w in SHOW])
        ax.scatter(
            p[rest, 0], p[rest, 1], s=4, color="#d4d4d4", label="other classes", rasterized=True
        )
        for j, w in enumerate(SHOW):
            m = y == kws.LABELS.index(w)
            ax.scatter(
                p[m, 0],
                p[m, 1],
                s=8,
                color=_style.COLORS[j],
                label=w.strip("_"),
                edgecolors="white",
                linewidths=0.3,
                rasterized=True,
            )
        ax.set(
            title=title, xlabel=f"PC1 ({ratio[0]:.0%} of variance)", ylabel=f"PC2 ({ratio[1]:.0%})"
        )
        ax.grid(False)
    axes[1].legend(loc="best", markerscale=2)
    fig.suptitle("PCA via SVD of the test set: the network pulls classes apart", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "kws_pca.png")
    (ROOT / "docs" / "results" / "pca.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
