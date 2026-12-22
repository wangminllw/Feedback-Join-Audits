"""Generate full TPC-H with DuckDB. Store degrees and bag-join ground truth."""

import duckdb, numpy as np, sys, json, time
from pathlib import Path
from bench_tpch import periods


def generate(sf, out):
    db = out / f"sf{sf}.duckdb"
    if db.exists():
        raise FileExistsError(db)
    with duckdb.connect(str(db), config={"threads": 4, "memory_limit": "4GB"}) as c:
        c.execute("SET preserve_insertion_order=false")
        c.execute("LOAD tpch")
        t = time.monotonic()
        c.execute("call dbgen(sf=?)", [sf])
        print(sf, "dbgen", time.monotonic() - t, flush=True)
        n, m = c.execute(
            "select (select count(*) from customer), (select count(*) from orders)"
        ).fetchone()
        assert (n, m) == (150000 * sf, 1500000 * sf)
        cases = []
        for case, (a, b, x, y) in enumerate(periods, 1):
            for view, f, l in [("wa", a, b), ("wb", x, y)]:
                c.execute(
                    f"create or replace temp table {view} as select o_custkey as k from orders where o_orderdate >= date '{f}' and o_orderdate < date '{l}'"
                )
            truth = c.execute("select count(*) from wa join wb using (k)").fetchone()[0]
            d = c.execute(
                """with a as(select k,count(*) v from wa group by k), b as(select k,count(*) v from wb group by k)
            select c_custkey as id,coalesce(a.v,0) as l,coalesce(b.v,0) as r from customer left join a on c_custkey=a.k left join b on c_custkey=b.k order by id"""
            ).fetchnumpy()
            assert np.array_equal(d["id"], np.arange(1, n + 1)) and int(d["l"] @ d["r"]) == truth
            assert max(d["l"].max(), d["r"].max()) < 256
            np.column_stack([d["l"], d["r"]]).astype("uint8").tofile(out / f"{sf}-{case}.bin")
            cases.append(dict(case=case, dates=[a, b, x, y], customers=n, orders=m, truth=truth))
            print(sf, case, truth, flush=True)
        (out / f"sf{sf}.json").write_text(json.dumps(cases, indent=2))
    db.unlink()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    for sf in (1, 10):
        generate(sf, out)
