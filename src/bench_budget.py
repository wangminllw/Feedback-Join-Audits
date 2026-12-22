"""Evaluate global lookup allocations, certificate decisions and synopsis access."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from bench_tpch import periods, per_customer
from join_audit import (
    Audit,
    extreme_weights,
    largest_options,
    observed_interval,
    ordered_inventory,
    policies,
)


CAPS = (32768, 65536, 131072, 262144, 524288, 1048576)
CHUNK_ROWS = 16384
BATCH_PROBE = """
    SELECT query.key,COALESCE(payload.depth,0)
    FROM UNNEST(from_json(?, '["BIGINT"]')) AS query(key)
    LEFT JOIN exact_degree_store AS payload USING(key)
"""
POINT_PROBE = "SELECT depth FROM exact_degree_store WHERE key = ?"
DUCKDB_CONFIG = {"threads": "1"}


def correlating_plans(left_by_key, inventory):
    """Evaluate all contiguous blocks with a signed folded-width correlation."""
    import numpy as np

    keys, left, right = ordered_inventory(left_by_key, inventory)
    n = len(keys)
    if n == 0 or n * max(map(abs, left)) * max(map(abs, right)) >= 2**62:
        return policies(left_by_key, inventory)
    values = np.asarray(left, dtype=np.int64)
    plans = []
    for remaining in range(n, 0, -1):
        weights = extreme_weights(right, remaining)
        coefficients = (
            tuple(-weight for weight in weights) + (0,) * (remaining % 2) + tuple(reversed(weights))
        )
        widths = np.correlate(values, np.asarray(coefficients, dtype=np.int64), mode="valid")
        start = int(np.argmin(widths))
        plans.append(Audit(keys[:start] + keys[start + remaining :], int(widths[start])))
    return (*plans, Audit(keys, 0))


def allocate_all(plans, total):
    import numpy as np

    sentinel = np.iinfo(np.int64).max // 4
    if sum(options[0].worst_width for options in plans) >= sentinel:
        raise OverflowError("Integer widths exceed the safe vectorized range.")
    before = np.full(total + 1, sentinel, dtype=np.int64)
    before[0] = 0
    history = []
    for options in plans:
        after = np.full_like(before, sentinel)
        counts = np.full(total + 1, -1, dtype=int)
        for selected, option in enumerate(options[: total + 1]):
            tail = after[selected:]
            shifted = before[: total + 1 - selected] + option.worst_width
            mask = shifted < tail
            tail[mask] = shifted[mask]
            counts[selected:][mask] = selected
        before = after
        history.append(counts)
    remaining = int(np.argmin(before))
    answer = {}
    for bucket, counts in reversed(list(enumerate(history))):
        answer[bucket] = int(counts[remaining])
        remaining -= answer[bucket]
    assert remaining == 0
    return [answer[i] for i in range(len(plans))]


def join_probe(connection, keys):
    if not keys:
        return {}
    return dict(
        connection.execute(BATCH_PROBE, [json.dumps(keys, separators=(",", ":"))]).fetchall()
    )


def prepare(database, dates):
    import duckdb

    with duckdb.connect(str(database), config=DUCKDB_CONFIG) as con:
        con.execute("INSTALL tpch")
        con.execute("LOAD tpch")
        con.execute("CALL dbgen(sf=0.05)")
        source, truth = per_customer(con, dates)
        for side in ("a", "b"):
            con.execute(f"CREATE TABLE operator_{side} AS SELECT key FROM window_{side}")
        con.execute(
            "CREATE TABLE exact_degree_store AS SELECT key, COUNT(*) AS depth FROM window_b GROUP BY key"
        )
        con.execute("CREATE UNIQUE INDEX key_index ON exact_degree_store (key)")
    return source, truth


def benchmark_operators(database, exact, truth):
    import duckdb

    expected = Counter({key: a * b for key, (a, b) in exact.items() if a * b})
    query = "SELECT a.key FROM operator_a a JOIN operator_b b USING (key)"
    measurements = {}
    with duckdb.connect(str(database), read_only=True, config=DUCKDB_CONFIG) as con:
        for method in ("buffered", "streamed"):
            timings = []
            peak = 0
            for _ in range(3):
                start = perf_counter()
                relation = con.execute(query)
                if method == "buffered":
                    result = relation.fetchall()
                    peak = max(peak, len(result))
                    counts = Counter(key for (key,) in result)
                else:
                    counts = Counter()
                    while chunk := relation.fetchmany(CHUNK_ROWS):
                        peak = max(peak, len(chunk))
                        counts.update(key for (key,) in chunk)
                timings.append(perf_counter() - start)
                assert counts == expected and sum(counts.values()) == truth
            measurements[method] = dict(seconds=median(timings), peak_result_rows=peak)
    return measurements


def replay_case(database, case, dates, plans_log):
    import duckdb

    source, truth = prepare(database, dates)
    exact = {key: (a, b) for key, a, b in source}
    operators = benchmark_operators(database, exact, truth)
    rows = []
    for bucket_count in (64, 128):
        bucketing = defaultdict(list)
        with duckdb.connect(str(database), read_only=True, config=DUCKDB_CONFIG) as con:
            started = perf_counter()
            releases = con.execute(
                """
                SELECT c.c_custkey%? AS bucket,COALESCE(depth,0) AS depth,COUNT(*) AS slots
                FROM customer c LEFT JOIN exact_degree_store r ON c.c_custkey=r.key
                GROUP BY ALL ORDER BY 1,2
            """,
                [bucket_count],
            ).fetchall()
            synopsis_seconds = perf_counter() - started
        inventory = defaultdict(list)
        for bucket, degree, count in releases:
            inventory[bucket] += [degree] * count
        for key, a, b in source:
            bucketing[key % bucket_count].append((key, a, b))
        left = [{key: a for key, a, b in bucketing[i]} for i in sorted(bucketing)]
        right = [inventory[i] for i in sorted(bucketing)]
        plan_classes = {}
        for name, constructor in (
            ("minimax_dp", correlating_plans),
            ("largest_dp", largest_options),
        ):
            started = perf_counter()
            options = [constructor(a, b) for a, b in zip(left, right)]
            plan_classes[name] = options, perf_counter() - started
        assert plan_classes["minimax_dp"][0][0] == policies(left[0], right[0])
        for fraction in (0.05, 0.15, 0.30, 0.50):
            baseline = [int(len(bucket) * fraction) for bucket in left]
            budget = sum(baseline)
            for kind in ("proportional", "minimax_dp", "largest_dp"):
                options, table_seconds = plan_classes[
                    "minimax_dp" if kind == "proportional" else kind
                ]
                started = perf_counter()
                allocation = baseline if kind == "proportional" else allocate_all(options, budget)
                allocation_seconds = perf_counter() - started
                audited = tuple(options[i][count] for i, count in enumerate(allocation))
                keys = [key for plan in audited for key in plan.inspected]
                with duckdb.connect(str(database), read_only=True, config=DUCKDB_CONFIG) as con:
                    started = perf_counter()
                    recovered = join_probe(con, keys)
                    first_batch_seconds = perf_counter() - started
                    repeated = []
                    for _ in range(3):
                        started = perf_counter()
                        assert join_probe(con, keys) == recovered
                        repeated.append(perf_counter() - started)
                    point_keys = keys[:32]
                    started = perf_counter()
                    points = {}
                    for key in point_keys:
                        row = con.execute(POINT_PROBE, [key]).fetchone()
                        points[key] = row[0] if row else 0
                    point_seconds = perf_counter() - started
                    assert points == {key: recovered[key] for key in point_keys}
                    if keys and fraction == 0.05 and bucket_count == 64 and kind == "minimax_dp":
                        for name, statement, parameters in (
                            ("batch", BATCH_PROBE, [json.dumps(keys, separators=(",", ":"))]),
                            ("point", POINT_PROBE, [keys[0]]),
                        ):
                            plans_log[f"case_{case}_{name}"] = con.execute(
                                "EXPLAIN ANALYZE " + statement, parameters
                            ).fetchone()[1]
                assert recovered == {key: exact[key][1] for key in keys}
                ends = [
                    observed_interval(a, b, {key: recovered[key] for key in plan.inspected})
                    for a, b, plan in zip(left, right, audited)
                ]
                lo, hi = map(sum, zip(*ends))
                assert lo <= truth <= hi
                decisions = {cap: "buffered" if hi <= cap else "streamed" for cap in CAPS}
                assert all(truth <= cap for cap, path in decisions.items() if path == "buffered")
                rows.append(
                    dict(
                        case=case,
                        buckets=bucket_count,
                        fraction=fraction,
                        method=kind,
                        matched_budget=budget,
                        spent=len(keys),
                        width=hi - lo,
                        lower=lo,
                        upper=hi,
                        declared=sum(plan.worst_width for plan in audited),
                        certified_thresholds=sum(hi <= cap or lo > cap for cap in CAPS),
                        buffered_choices=sum(path == "buffered" for path in decisions.values()),
                        oracle_buffered_choices=sum(truth <= cap for cap in CAPS),
                        estimated_operator_seconds=sum(
                            operators[path]["seconds"] for path in decisions.values()
                        ),
                        join_count=truth,
                        synopsis_bytes=12 * len(releases),
                        probe_bytes=12 * len(keys),
                        bytes_key_resolved_inventory=12 * len(source),
                        synopsis_seconds=synopsis_seconds,
                        plan_table_seconds=table_seconds,
                        cold_connection_batch_seconds=first_batch_seconds,
                        warm_batch_seconds=median(repeated),
                        warm_point_count=len(point_keys),
                        warm_point_seconds=point_seconds,
                        allocation_seconds=allocation_seconds,
                    )
                )
    return rows, operators


def main(output):
    from importlib.metadata import version

    rows, plans, operators = [], {}, {}
    with TemporaryDirectory(prefix="join-audit-") as temp:
        database = Path(temp) / "workload.duckdb"
        for case, dates in enumerate(periods, 1):
            records, operators[case] = replay_case(database, case, dates, plans)
            rows.extend(records)
            database.unlink()
            print(f"Completed TPC-H window pair {case} of {len(periods)}.", flush=True)
    (output / "budget-query-plans.json").write_text(
        json.dumps(plans, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "budget-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    triples = list(zip(rows[::3], rows[1::3], rows[2::3]))
    assert all(b["declared"] <= min(a["declared"], c["declared"]) for a, b, c in triples)
    methods = ("proportional", "minimax_dp", "largest_dp")
    summary = dict(
        duckdb=version("duckdb"),
        caps=CAPS,
        matched_configs=len(triples),
        strict_minimax_improvements={
            methods[i]: sum(t[1]["declared"] < t[i]["declared"] for t in triples) for i in (0, 2)
        },
        median_worst_reduction={
            methods[i]: median(
                (t[i]["declared"] - t[1]["declared"]) / max(1, t[i]["declared"]) for t in triples
            )
            for i in (0, 2)
        },
        total_threshold_certifications={
            k: sum(r["certified_thresholds"] for r in rows if r["method"] == k) for k in methods
        },
        safe_buffered_choices={
            k: sum(r["buffered_choices"] for r in rows if r["method"] == k) for k in methods
        },
        oracle_buffered_choices=sum(
            r["oracle_buffered_choices"] for r in rows if r["method"] == methods[0]
        ),
        median_cost_ms={
            field: 1000 * median(r[field] for r in rows if r["method"] == "minimax_dp")
            for field in (
                "plan_table_seconds",
                "allocation_seconds",
                "cold_connection_batch_seconds",
                "warm_batch_seconds",
                "warm_point_seconds",
            )
        },
        operator_measurements=operators,
    )
    (output / "budget-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    main(Path(__file__).parent)
