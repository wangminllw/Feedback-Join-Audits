"""Certify that the envelope issues exactly the optimal final set after first replies."""

from pathlib import Path
from collections import Counter
from link import data
from support import plan
import numpy as np
import csv, sys, json


def gate(A, t):
    top = sum(max(x) for x in A)
    if t < 0 or top <= t:
        return "stop"
    maxima = []
    prefix = []
    for a in A:
        V = set(a)
        assert 0 in V
        maxima.append(max(V))
        j = 0
        while j + 1 in V:
            j += 1
        prefix.append(j)
    P = sum(prefix)
    return (
        "certified"
        if all(t >= top - m or t <= P - r for m, r in zip(maxima, prefix))
        else "fallback"
    )


def evaluate(dataset, path, base):
    def jobs():
        if dataset == "bib":
            for y, a, group in data(path):
                for block in [8, 32, 128, 0]:
                    for o in range(0, len(group), block or len(group)):
                        yield (y, block, o), a, group[o : o + (block or len(group))], (1, 2, 3, 4)
        else:
            z = np.load(path)
            group = list(zip(z["ranking"].tolist(), z["chosen"].tolist()))
            for block in [8, 32]:
                for o in range(0, len(group), block):
                    yield ("", block, o), z["weights"].tolist() + [0], group[o : o + block], (
                        1,
                        2,
                        4,
                        8,
                    )

    fn = base / ("data/link.csv" if dataset == "bib" else "extension/products.csv")
    with fn.open() as f:
        ref = {}
        for r in csv.DictReader(f):
            if dataset == "bib":
                if r["rank"] != "1":
                    continue
                ref[r["year"], int(r["size"]), int(r["offset"]), int(r["cap_per_source"])] = int(
                    r["envelope"]
                ) - int(r["feedback"])
            else:
                if r["k"] != "1" or r["method"] not in ("Envelope", "Exact"):
                    continue
                key = ("", int(r["size"]), int(r["offset"]), int(r["rate"]))
                ref[key] = ref.get(key, 0) + (1 if r["method"] == "Envelope" else -1) * int(
                    r["reads"]
                )
    seen = 0
    tally = Counter()
    for tag, a, G, rates in jobs():
        for rate in rates:
            cap = rate * len(G)
            firstset = plan([a] * len(G), cap, [-1] * len(G))
            remaining = []
            t = cap
            for probes, (rank, truth) in zip(firstset, G):
                allowed = set(probes)
                first = next(
                    (i for i in (rank if dataset == "bib" else rank[:1]) if i in allowed), None
                )
                if first == truth:
                    t -= a[truth]
                else:
                    remaining.append([x for j, x in enumerate(a) if j != first])
            v = gate(remaining, t)
            delta = ref[(*tag, rate)]
            assert delta >= 0 and (v == "fallback" or delta == 0)
            size = "all" if dataset == "bib" else tag[1]
            tally[size, v] += 1
            tally[size, "strict"] += int(delta > 0)
            seen += 1
    assert seen == len(ref)
    return {str(k): n for k, n in sorted(tally.items())}


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    z = {
        key: evaluate(key, Path(path), base) for key, path in zip(("product", "bib"), sys.argv[1:3])
    }
    print(z)
    Path(sys.argv[3]).write_text(json.dumps(z, indent=2))
