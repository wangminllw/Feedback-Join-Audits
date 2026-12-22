"""Recreate the scale and feedback summaries and vector figures."""

import sys, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def read(name):
        return pd.read_csv(root / (name + ".csv"))

    blocks = read("blocks")
    assert (
        len(blocks) == 216
        and (blocks.lo <= blocks.truth).all()
        and (blocks.truth <= blocks.hi).all()
    )
    v = blocks.pivot(index=["sf", "case", "buckets", "pct"], columns="method", values="worst")
    for sf, d in v.groupby(level=0):
        print(
            "SF",
            sf,
            "ties with largest",
            sum(d.optimal == d.largest),
            "gain over smallest",
            (1 - d.optimal / d.smallest).median(),
        )
    x = read("native")
    assert len(x) == 336
    for (_, _, _, cap), g in x.groupby(["sf", "case", "target", "cap"]):
        assert g.menu.nunique() == 1
        vals = json.loads(g.menu.iloc[0])
        assert len(vals) == cap + 1 and all(i >= j >= 0 for i, j in zip(vals, vals[1:]))
    ns = x.groupby(["sf", "case", "n", "cap", "band"], as_index=False).ms.median()
    v = ns.query("sf==10").groupby(["n", "band", "cap"]).ms.median().reset_index()
    print(v.to_string(index=False))
    products = read("products")
    assert len(products) == 24192
    print("Product totals")
    print(
        products.groupby(["size", "k", "method"])[["reads", "hits", "first", "rounds"]]
        .sum()
        .to_string()
    )
    d = products.query("k==1").pivot(
        index=["size", "offset", "rate"], columns="method", values="reads"
    )
    for size, g in d.groupby(level=0):
        print(
            "size",
            size,
            "reduction",
            1 - g.Exact.sum() / g.Fixed.sum(),
            "extra over envelope",
            int((g.Envelope - g.Exact).sum()),
            sum(g.Exact < g.Envelope),
        )
    print("RTT", read("rtt").groupby("delay").ms.median().to_dict(), read("redis_ping").ms.median())
    stats = {}
    for name in ["redis", "rpc"]:
        data = read(name)
        for delay, g in data.groupby("delay"):
            assert len(g) == 1152
            g = (
                g.groupby(["offset", "rate", "method"])
                .agg(ms=("ms", "median"), reads=("reads", "first"), rounds=("rounds", "first"))
                .reset_index()
            )
            summary = g.groupby("method").agg(
                ms=("ms", "mean"), reads=("reads", "sum"), rounds=("rounds", "sum")
            )
            pairs = g.pivot(index=["offset", "rate"], columns="method", values="ms")
            print(name, delay, "Exact faster", sum(pairs.Exact < pairs.Fixed), "of", len(pairs))
            print(summary.to_string())
            stats[name, delay] = summary
    plt.rcParams.update(
        {"pdf.fonttype": 42, "font.size": 7.2, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(3.41, 1.7))

    def save(fig, axes, name):
        for ax in axes:
            ax.grid(axis="y", alpha=0.27, lw=0.5)
            ax.tick_params(length=2.5, pad=1)
            ax.minorticks_off()
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=3,
            borderaxespad=0.03,
            frameon=False,
            columnspacing=1,
            handlelength=1.8
        )
        fig.subplots_adjust(left=0.105, right=0.97, top=0.88, bottom=0.35, wspace=0.38)
        fig.savefig(out / name, bbox_inches="tight", pad_inches=0.02)

    for ax, cap in zip(axes, [32, 128]):
        for b, fmt, col, label in [
            (0, "o--", "#ac4821", "Full depth"),
            (1, "s-", "#164a6a", "Budget band"),
        ]:
            z = v[(v.cap == cap) & (v.band == b)]
            ax.plot(range(len(z)), z.ms, fmt, lw=1.2, ms=3.8, color=col, mfc="white", label=label)
        ax.set_yscale("log")
        ax.set_title(r"Budget $\Gamma = %d$" % cap, fontsize=8, pad=3)
        ax.set_xlabel("Keys per bucket", labelpad=2)
        if cap == 32:
            ax.set_xticks(range(5), ["127", "511", "2k", "8k", "33k"])
            ax.set_yticks([0.5, 2, 10, 50, 250], ["0.5", "2", "10", "50", "250"])
            ax.set_ylabel("Time (ms)", labelpad=1)
        else:
            ax.set_xticks(range(3), ["127", "511", "2k"])
            ax.set_yticks([5, 20, 100, 500], ["5", "20", "100", "500"])
    save(fig, axes, "scan.pdf")
    fig, axes = plt.subplots(1, 2, figsize=(3.41, 1.7))
    g = products.query("size==32 and k==1").groupby(["rate", "method"]).reads.sum().unstack()
    for method, sty, color in [("Fixed", "o--", "#ac4821"), ("Exact", "s-", "#164a6a")]:
        axes[0].plot(
            range(4), g[method] / 1e6, sty, ms=3.9, mfc="white", color=color, label=method, lw=1.15
        )
        axes[1].plot(
            [0, 2, 10],
            [stats["rpc", d].loc[method, "ms"] for d in (0, 2, 10)],
            sty,
            ms=3.9,
            mfc="white",
            color=color,
            lw=1.15,
        )
    axes[0].set_xticks(range(4), [1, 2, 4, 8])
    axes[0].set_ylim(0, 5)
    axes[0].set_title("Pair checks (millions)", pad=4, fontsize=7.6)
    axes[0].set_xlabel("Cap per source", labelpad=2)
    axes[1].set_xticks([0, 2, 10])
    axes[1].set_ylim(0, 22)
    axes[1].set_title("Mean task time (ms)", pad=4, fontsize=7.6)
    axes[1].set_xlabel("Added delay (ms)", labelpad=2)
    save(fig, axes, "latency.pdf")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
