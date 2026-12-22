"""Offline verification of stored menus, paired timings, product probes and truth."""

from pathlib import Path
import csv, json, sys
import numpy as np
from goods import run
from phase_native import check


def verify(base):
    check()

    def read(n):
        with (base / (n + ".csv")).open() as f:
            return list(csv.DictReader(f))

    raw = read("products")
    assert len(raw) == 24192
    ref = {
        (int(r["offset"]), int(r["rate"]), r["method"]): r
        for r in raw
        if int(r["size"]) == 32 and int(r["k"]) == 1
    }
    assert len(ref) == 404 * 4
    z = np.load(base / "goods.npz")
    a, r, y = [z[x] for x in ("weights", "ranking", "chosen")]
    table = (y[:, None] == np.arange(len(a))[None, :]).ravel().astype(np.uint8)
    for (off, rate, method), v in ref.items():
        B = int(v["B"])
        result = run(a, r, off, B, rate, 1, method, table.__getitem__, True)
        assert all(result[k] == int(v[k]) for k in result)
        chosen = y[off : off + B]
        assert result["lo"] <= int(v["truth"]) == a[chosen[chosen >= 0]].sum() <= result["hi"]
    for svc, n in [("redis", 1152), ("rpc", 3456)]:
        rows = read(svc)
        assert len(rows) == n
        assert len({(i["delay"], i["offset"], i["rate"], i["rep"], i["method"]) for i in rows}) == n
        for row in rows:
            v = ref[int(row["offset"]), int(row["rate"]), row["method"]]
            assert all(row[k] == v[k] for k in v if k != "size")
    blocks = read("blocks")
    assert len(blocks) == 216
    for row in blocks:
        truth = json.loads((base / ("sf" + row["sf"] + ".json")).read_text())[int(row["case"]) - 1][
            "truth"
        ]
        assert int(row["lo"]) <= int(row["truth"]) == truth <= int(row["hi"])
    menus = {}
    rows = read("native")
    assert len(rows) == 336
    for row in rows:
        k = (row["sf"], row["case"], row["n"], row["cap"])
        menu = json.loads(row["menu"])
        assert menu == menus.setdefault(k, menu)
        assert len(menu) == int(row["cap"]) + 1 and menu[-1] == int(row["width"])
        assert min(menu) >= 0 and all(a >= b for a, b in zip(menu, menu[1:]))
    assert len(menus) == 64
    print(
        "Verified 64 native inputs, 216 block results, 1616 fresh product verdicts and 4608 service measurements."
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
