"""Independent endpoint-only planner. Use batches of SQL point reads on actual trips."""

from itertools import combinations, permutations
from functools import cache
import sys
import csv
import duckdb
import hashlib
from bench_taxi_threshold import DATA_SHA256


def plan(A, B, t):
    @cache
    def f(indices, Y, T, r):
        x = sorted(A[i] for i in indices)
        if sum(a * b for a, b in zip(x, Y)) <= T:
            return 0, (), 1
        if sum(a * b for a, b in zip(x, Y[::-1])) > T:
            return 0, (), 0
        best = (len(indices), (), None)
        for k in range(1, len(indices)):
            if k >= best[0]:
                break
            for S in combinations(indices, k):
                J = tuple(j for j in indices if j not in S)
                cost = k
                for vals in set(permutations(Y, k)):
                    b = list(Y)
                    for v in vals:
                        b.remove(v)
                    h = T - sum(A[i] * v for i, v in zip(S, vals))
                    if r == 1:
                        z = sorted(A[i] for i in J)
                        if (
                            sum(a * v for a, v in zip(z, b[::-1]))
                            <= h
                            < sum(a * v for a, v in zip(z, b))
                        ):
                            cost = 999
                            break
                    else:
                        cost = max(cost, k + f(J, tuple(b), h, r - 1)[0])
                        if cost >= best[0]:
                            break
                if cost < best[0]:
                    best = cost, S, None
        return best

    return f


def run(path, out):
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == DATA_SHA256
    c = duckdb.connect(config={"threads": "1"})
    c.execute(
        """create table counts as with obs as (select tpep_pickup_datetime::date d,PULocationID p,DOLocationID q from read_parquet(?) where day(tpep_pickup_datetime) in (3,7,16,29) and year(tpep_pickup_datetime)=2023 and month(tpep_pickup_datetime)=1),
 a as (select d,p k,count(*) x from obs group by all), b as (select d,q k,count(*) y from obs group by all)
 select strftime(d,'%Y-%m-%d') dt,k,coalesce(x,0) x,coalesce(y,0) y from (select distinct d from obs) cross join range(1,264) r(k) left join a using(d,k) left join b using(d,k)""",
        [path],
    )

    @cache
    def data(d, e, m):
        A = dict(
            c.execute("select k,x from counts where dt=? and k%64=? order by k", [d, m]).fetchall()
        )
        Y = tuple(
            v
            for (v,) in c.execute(
                "select y from counts where dt=? and k%64=? order by y", [e, m]
            ).fetchall()
        )
        return A, Y

    with open(out, "w") as file:
        w = csv.writer(file)
        w.writerow("date residue cap fixed_reads two_reads rounds approve".split())
        for row in csv.DictReader(open("frontier.csv")):
            d, e, m, t = row["date"], row["other"], int(row["residue"]), int(row["low"])
            A, Y = data(d, e, m)
            indices = tuple(A)
            f = plan(A, Y, t)
            costs = []
            for r, key in [(1, "fixed"), (2, "two")]:
                B = Y
                J = indices
                T = t
                reads = steps = 0
                assert f(indices, Y, t, r)[0] == int(row[key])
                while True:
                    v, S, label = f(J, B, T, r - steps)
                    if label is not None:
                        break
                    assert S and steps < r
                    # only requested keys cross this interface
                    reply = c.execute(
                        "select k,y from counts where dt=? and k in ("
                        + ",".join(map(str, S))
                        + ") order by k",
                        [e],
                    ).fetchall()
                    assert len(reply) == len(S)
                    b = list(B)
                    for j, z in reply:
                        b.remove(z)
                        T -= A[j] * z
                    B = tuple(b)
                    J = tuple(j for j in J if j not in S)
                    steps += 1
                    reads += len(S)
                assert reads <= int(row[key])
                costs.append(reads)
                if r == 1:
                    expected = label
                assert label == expected
            truth = c.execute(
                "select sum(a.x*b.y) from counts a join counts b using(k) where a.dt=? and b.dt=? and a.k%64=?",
                [d, e, m],
            ).fetchone()[0]
            assert label == int(truth <= t)
            w.writerow([d, m, t, *costs, steps, label])
            f.cache_clear()


if __name__ == "__main__":
    run(*sys.argv[1:])
