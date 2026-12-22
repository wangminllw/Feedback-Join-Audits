"""Real product linkage. Only the verifier can access the match flags during planning."""

import csv, io, sys, hashlib, zipfile, time, socket, struct, random, itertools
from pathlib import Path
from collections import defaultdict
from multiprocessing import Process
import numpy as np
from support import plan, scan
from link import tokens
from time import perf_counter_ns

digest = "fcd72e223d51ce5b0d6b1d68034a438ba95cf2940431e209a57910b067cc4811"


def prepare(zpath, output):
    assert hashlib.sha256(zpath.read_bytes()).hexdigest() == digest
    with zipfile.ZipFile(zpath) as z:

        def read(f):
            return list(csv.DictReader(io.StringIO(z.read(f + ".csv").decode("latin1"))))

        A = sorted(read("Amazon"), key=lambda x: x["id"])
        G = sorted(read("GoogleProducts"), key=lambda x: x["id"])
        gold = defaultdict(list)
        ids = {x["id"]: j for j, x in enumerate(A)}
        for r in read("Amzon_GoogleProducts_perfectMapping"):
            gold[r["idGoogleBase"]].append(ids[r["idAmazon"]])
    assert len(A) == len(ids) == 1363 and len(G) == 3226 and len(gold) == 1291
    # A catalog index has one posting per distinct token and product.
    sets = [tokens(x["title"]) for x in A]
    freq = np.array(list(map(len, sets)), dtype=np.int32)
    index = defaultdict(list)
    for j, s in enumerate(sets):
        for w in s:
            index[w].append(j)
    ranked = []
    selected = []
    for r in G:
        a = gold.get(r["id"], [])
        if len(a) > 1:
            continue
        s = tokens(r["name"])
        hits = np.zeros(len(freq), dtype=np.int32)
        for w in s:
            hits[index[w]] += 1
        score = hits / np.maximum(1, len(s) + freq - hits)
        ranked.append(np.argsort(-score, kind="stable")[:16])
        selected.append(a[0] if a else -1)
    assert len(selected) == 3217 and selected.count(-1) == 1935
    np.savez_compressed(
        output / "goods.npz",
        weights=freq,
        ranking=np.array(ranked, dtype=np.int32),
        chosen=np.array(selected, dtype=np.int32),
    )


def recv(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise EOFError()
        b.extend(c)
    return b


def serve(listener, table):
    s, _ = listener.accept()
    with s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            n, delay = struct.unpack("!II", recv(s, 8))
            if n == 0xFFFFFFFF:
                break
            q = np.frombuffer(recv(s, n * 4), dtype="<u4")
            a = table[q]
            if delay:
                time.sleep(delay / 1000)
            s.sendall(b"!" + a.tobytes())


class Rpc:
    def __init__(self, table):
        with socket.socket() as l:
            l.bind(("127.0.0.1", 0))
            l.listen()
            self.p = Process(target=serve, args=(l, table), daemon=True)
            self.p.start()
            self.s = socket.create_connection(l.getsockname(), timeout=30)
            self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.delay = 0

    def __call__(self, q):
        self.s.sendall(
            struct.pack("!II", len(q), self.delay) + q.astype("<u4", copy=False).tobytes()
        )
        return np.frombuffer(recv(self.s, len(q) + 1), np.uint8, offset=1)

    def close(self):
        self.s.sendall(struct.pack("!II", 0xFFFFFFFF, 0))
        self.s.close()
        self.p.join(5)
        assert self.p.exitcode == 0


def mask(w, t, method, check=False):
    # Each source has a pinned zero, so all candidates of one weight
    # have identical criticality. Compress duplicate weights for planning.
    B, m = w.shape
    if t < 0 or w.max(axis=1).sum() <= t:
        return np.zeros_like(w, dtype=bool)
    if method == "Envelope":
        top = w.max(axis=1)
        return w > np.maximum(0, t - int(top.sum()) + top)[:, None]
    a = [np.unique(x).tolist() + [0] for x in w]
    ids = plan(a, int(t), [-1] * B)
    if check:
        assert ids == scan(a, int(t), [-1] * B)
    # Relevant weights form a suffix under a pinned zero.
    boundary = np.array([v[min(s)] if s else int(max(v)) + 1 for v, s in zip(a, ids)])
    if check:
        for v, s, c in zip(a, ids, boundary):
            assert tuple(i for i, x in enumerate(v) if x >= c) == s
    return w >= boundary[:, None]


def run(weights, ranking, offset, B, rate, k, method, oracle, check=False):
    t = rate * B
    m = len(weights)
    w = np.tile(weights, (B, 1))
    active = mask(w, t, "Exact", check)
    fixed = int(active.sum())
    order = ranking[offset : offset + B, :k]
    first = np.zeros_like(active)
    first[np.arange(B)[:, None], order] = True
    first &= active
    if method == "Fixed":
        first = active
    got = n = rounds = hits = 0
    for step in range(2):
        if step == 0:
            q = first
        elif method == "Local":
            q = active & (w > 0)
        else:
            q = active & mask(w, t - got, method, check)
        pos = np.flatnonzero(q)
        if len(pos):
            n += len(pos)
            rounds += 1
            reply = oracle(pos + offset * m).astype(bool)
            yes = pos[reply]
            if step == 0:
                hits = len(yes)
            got += int(w.ravel()[yes].sum())
            w[q] = 0
            w[yes // m] = 0
        hi = got + int(w.max(axis=1).sum())
        if got > t or hi <= t:
            break
        assert method != "Fixed"
    assert n <= fixed and (got > t or hi <= t), (offset, B, t, k, method, n, fixed, got, hi)
    return dict(
        reads=n,
        first=int(first.sum()),
        hits=hits,
        rounds=rounds,
        verdict=int(got > t),
        lo=got,
        hi=hi,
    )


def write(out, key, rows):
    with (out / (key + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment(path, out):
    z = np.load(path)
    a, r, y = (z[x] for x in ("weights", "ranking", "chosen"))
    table = (y[:, None] == np.arange(len(a))[None, :]).ravel().astype(np.uint8)
    rows = []
    methods = ["Fixed", "Local", "Envelope", "Exact"]

    def trial(off, B, rate, k, method, oracle, check):
        begin = perf_counter_ns()
        res = run(a, r, off, B, rate, k, method, oracle, check)
        ms = (perf_counter_ns() - begin) * 1e-6
        j = y[off : off + B]
        truth = int(a[j[j >= 0]].sum())
        assert res["lo"] <= truth <= res["hi"] and res["verdict"] == int(truth > B * rate)
        return dict(offset=off, B=B, rate=rate, k=k, method=method, truth=truth, **res), ms

    for size in (8, 32):
        for off in range(0, len(y), size):
            B = min(size, len(y) - off)
            for rate in (1, 2, 4, 8):
                for k in (1, 4, 16):
                    g = [trial(off, B, rate, k, m, table.__getitem__, True)[0] for m in methods]
                    assert g[3]["reads"] <= g[2]["reads"] <= g[1]["reads"] <= g[0]["reads"]
                    rows.extend([dict(size=size, **v) for v in g])
    write(out, "products", rows)
    print("Validated", len(rows), flush=True)
    rpc = Rpc(table)
    rng = random.Random(322026)
    groups = rng.sample(list(range(0, len(y) - 31, 32)), 24)
    tasks = list(itertools.product(groups, (1, 2, 4, 8)))
    reference = {
        (x["offset"], x["rate"], x["method"]): x for x in rows if x["size"] == 32 and x["k"] == 1
    }
    timings = []
    ping = []
    try:
        for delay in (0, 2, 10):
            rpc.delay = delay
            for m in methods:
                trial(groups[0], 32, 1, 1, m, rpc, False)
            for rep in range(31):
                start = perf_counter_ns()
                rpc(np.empty(0, dtype=np.uint32))
                ping.append(dict(delay=delay, rep=rep, ms=(perf_counter_ns() - start) / 1e6))
            for rep in range(3):
                rng.shuffle(tasks)
                for off, rate in tasks:
                    rng.shuffle(methods)
                    for m in methods:
                        v, ms = trial(off, 32, rate, 1, m, rpc, False)
                        assert all(reference[off, rate, m][key] == val for key, val in v.items())
                        timings.append(dict(delay=delay, rep=rep, ms=ms, **v))
            print("RPC finished", delay, flush=True)
        write(out, "rtt", ping)
        write(out, "rpc", timings)
    finally:
        rpc.close()


if __name__ == "__main__":
    path, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".zip":
        prepare(path, out)
        path = out / "goods.npz"
    experiment(path, out)
