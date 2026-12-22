"""Run the same product tasks against a disposable Redis on loopback."""

import redis, os, time, sys, tempfile, socket, subprocess, csv, struct, shutil
from pathlib import Path
import numpy as np
from goods import run, write


def experiment(root, out):
    source = np.load(root / "goods.npz")
    a, r, y = [source[x] for x in ("weights", "ranking", "chosen")]
    with (root / "rpc.csv").open() as f:
        tasks = [x for x in csv.DictReader(f) if int(x["delay"]) == 0]
    assert len(tasks) == 1152
    server = os.getenv("REDIS_SERVER") or shutil.which("redis-server")
    assert server
    server = str(Path(server).resolve())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen(
            [
                server,
                "--port",
                str(port),
                "--dir",
                tmp,
                "--bind",
                "127.0.0.1",
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            stdout=subprocess.DEVNULL,
        )
        try:
            db = redis.Redis(host="127.0.0.1", port=port, socket_timeout=5)
            for _ in range(100):
                assert proc.poll() is None
                try:
                    if db.ping():
                        break
                except redis.ConnectionError:
                    time.sleep(0.04)
            assert db.info("server")["process_id"] == proc.pid
            assert not db.dbsize()
            key = struct.Struct("!I").pack
            db.mset({key(i * len(a) + int(j)): b"1" for i, j in enumerate(y) if j >= 0})
            assert db.dbsize() == 1282

            def probe(q):
                replies = db.mget(list(map(key, q.tolist())))
                return np.fromiter((x is not None for x in replies), np.uint8, count=len(q))

            def record(row):
                off, B, rate, k = [int(row[x]) for x in ("offset", "B", "rate", "k")]
                now = time.perf_counter_ns()
                v = run(a, r, off, B, rate, k, row["method"], probe)
                dur = (time.perf_counter_ns() - now) / 1e6
                assert all(int(row[x]) == j for x, j in v.items())
                return dict(row, ms=dur)

            for x in tasks[:12]:
                record(x)
            pings = []
            for i in range(101):
                start = time.perf_counter_ns()
                assert db.ping()
                pings.append((time.perf_counter_ns() - start) / 1e6)
            ver = db.info("server")["redis_version"]
            print(ver, "ping", np.median(pings), flush=True)
            rows = []
            for i, x in enumerate(tasks):
                rows.append(record(x))
                if i % 192 == 191:
                    print(i + 1, flush=True)
            write(out, "redis", rows)
            write(
                out, "redis_ping", [dict(client=redis.__version__, server=ver, ms=v) for v in pings]
            )
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    experiment(*map(Path, sys.argv[1:]))
