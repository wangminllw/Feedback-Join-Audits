"""Paired native test for Algorithm 1 and positive-price budget bands."""

from pathlib import Path
import sys, csv, json, ctypes as ct, random, time
import numpy as np
from phase_audit import phase_widths
from join_audit import folded_width, extreme_weights

lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "native/phase.so"))
ptr = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
lib.widths.argtypes = [
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ptr,
    ptr,
    ptr,
    np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS"),
]


def run(z, C, band):
    a, b, g = z
    assert len(a) == len(b) == len(g)
    ans = np.empty(C + 1, dtype=np.int64)
    if lib.widths(band, len(a), C, a, b, g, ans):
        raise ValueError("Unsupported degree, dimension or charge")
    return ans


def sorted_input(a, b, g):
    idx = np.argsort(a, kind="stable")
    return tuple(
        np.ascontiguousarray(x, dtype=np.int32)
        for x in (np.array(a)[idx], sorted(b), np.array(g)[idx])
    )


def check():
    rng = random.Random(3219)
    for trial in range(1000):
        n = rng.randint(1, 10 if trial < 500 else 28)
        a, b, g = [[rng.randrange(p, q) for _ in range(n)] for p, q in ((0, 20), (0, 20), (1, 6))]
        C = rng.randint(0, sum(g) + 3)
        x = sorted_input(a, b, g)
        ans = phase_widths([(dict(enumerate(a)), b, dict(enumerate(g)))], C)
        assert all(np.array_equal(ans, run(x, C, k)) for k in (0, 1))
        if trial < 500:
            vals = [10**16] * (C + 1)
            for mask in range(1 << n):
                spend = sum(c for j, c in enumerate(g) if mask >> j & 1)
                if spend > C:
                    continue
                left = sorted(c for j, c in enumerate(a) if not mask >> j & 1)
                vals[spend] = min(vals[spend], folded_width(left, extreme_weights(b, len(left))))
            assert np.array_equal(np.minimum.accumulate(vals), ans)
    print("Verified 1000 menus against Python, including 500 against all subsets.", flush=True)


def bench(root, out):
    check()
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for sf in [1, 10]:
        info = json.loads((root / f"sf{sf}.json").read_text())
        (out / f"sf{sf}.json").write_text(json.dumps(info, indent=2))
        for r in info:
            case = r["case"]
            data = np.fromfile(root / f"{sf}-{case}.bin", np.uint8).reshape(-1, 2).astype(np.int64)
            assert data[:, 0] @ data[:, 1] == r["truth"]
            for target in [128, 512, 2048, 8192, 32768]:
                d = round(len(data) / target)
                if d % 5 == 0:
                    d += 1
                ids = np.arange(d, len(data) + 1, d)
                n = len(ids)
                a, b = data[ids - 1].T
                z = sorted_input(a, b, 1 + (37 * ids + 11) % 5)
                for C in [32, 128] if target <= 2048 else [32]:
                    paired = target <= 2048
                    ref = run(z, C, 1)
                    if paired:
                        assert np.array_equal(ref, run(z, C, 0))
                    assert ref[0] == folded_width(
                        list(map(int, z[0])), extreme_weights(list(map(int, z[1])), n)
                    )
                    assert min(ref) >= 0 and (np.diff(ref) <= 0).all()
                    for rep in range(3):
                        for band in ([0, 1] if (case + rep) % 2 else [1, 0]) if paired else [1]:
                            start = time.perf_counter_ns()
                            v = run(z, C, band)
                            dur = (time.perf_counter_ns() - start) / 1e6
                            assert np.array_equal(ref, v)
                            rows.append(
                                dict(
                                    sf=sf,
                                    case=case,
                                    target=target,
                                    divisor=d,
                                    n=n,
                                    cap=C,
                                    band=band,
                                    rep=rep,
                                    ms=dur,
                                    dp_bytes=32 * (C + 1) * ((min(n, C) if band else n // 2) + 1),
                                    initial=v[0],
                                    width=v[-1],
                                    menu=json.dumps(v.tolist()),
                                )
                            )
            print(sf, case, len(rows), flush=True)
    with (out / "native.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    bench(*map(Path, sys.argv[1:]))
