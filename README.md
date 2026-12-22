# When Does Feedback Help? Minimax Join Audits with Anonymous Degree Inventories

Run the commands from the repository root on Linux x86-64 with CPython 3.12 and assertions enabled. The reference run used Python 3.12.16.

```sh
python -m pip install duckdb==1.4.4 numpy==2.3.5 scipy==1.17.0
```

## Check the published results

These commands use the reference files in `data/` and require no downloads after setup.

```sh
python src/verify_replay.py --finite-only
python src/audit_rounds.py data
python src/compare_split.py data/split.csv
python src/stats_link.py data/link.csv
```

The first command checks the finite games, proof examples and SQL cap decisions. The remaining commands summarize the 6,759 taxi cuts, the split policies and the 4,776 bibliographic settings.

## Replay from source data

Download the January 2023 NYC TLC yellow taxi records and Leipzig's DBLP–ACM benchmark. Leave the latter zipped. The scripts verify both inputs by SHA-256. DuckDB installs its TPC-H extension on first use and generates the tables at scale factor 0.05.

```sh
curl -fL https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet -o taxi.parquet
curl -fL https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip -o bibliography.zip
python src/verify_replay.py taxi.parquet
python src/verify_rounds.py taxi.parquet
python src/run_linkage.py bibliography.zip
```

If automatic extension installation fails, install the matching DuckDB extension before replay.

```sh
extdir="$HOME/.duckdb/extensions/v1.4.4/linux_amd64"
mkdir -p "$extdir"
curl -fL https://extensions.duckdb.org/v1.4.4/linux_amd64/tpch.duckdb_extension.gz -o tpch.duckdb_extension.gz
gzip -dc tpch.duckdb_extension.gz > "$extdir/tpch.duckdb_extension"
```

## Paper and code

| Paper result | Source in `src/` | Reference files in `data/` |
|---|---|---|
| Unit costs, largest-first test and SQL caps | `join_audit.py`, `diagnostic.py`, `bench_budget.py` | `tpch-*`, `taxi-join-*`, `taxi-global-*`, `diagnostic.*`, `budget-*` |
| Weighted budgets and Algorithm 1 | `weighted_audit.py`, `phase_audit.py`, `bench_phase.py`, `scale_scan.py` | `weighted-taxi-*`, `phase-taxi.json`, `scale-scan.csv` |
| Thresholds, feedback and early stopping | `decision_audit.py`, `batch_scores.py`, `frontier.py`, `replay_rounds.py`, `split.py` | `taxi-threshold-*`, `frontier.csv`, `actual.csv`, `split.csv` |
| Single-choice joins | `support.py`, `link.py`, `verify_link.py` | `choice.json`, `link.csv` |
| Section 5.1 auxiliary checks | `regression/` | `threeway-*`, `grouped-lp-*`, `erased-audit-*` |

Section 5.1 reports 4,420 rows checked by `python src/verify_replay.py taxi.parquet`. The driver stages the modules in `src/regression/` with the shared code in a temporary directory. Run the driver from the repository root.

| Benchmark | Rows |
|---|---:|
| TPC-H and SQL budgets | 180 + 96 |
| Taxi joins, shared budgets and weighted budgets | 240 + 144 + 240 |
| Threshold certificates | 2,240 |
| Three-way joins, missing replies and grouped LP | 768 + 16 + 496 |
| **Total** | **4,420** |

The 768 quartile decisions and the 6,759 distinct cuts are checked separately from this total. The replay commands use temporary files and leave the references unchanged. Timing columns depend on the machine and are excluded from equality checks. In `link.csv`, `rank` is the first-pass limit, `size=0` denotes a full year and `feedback` counts all checks under Exact.

## Native scan, product linkage and services

The extension/ directory contains the measured records. The native code needs GNU Make and a C++17 compiler. The paired scan ran with GCC 14.2, -O3 and one pinned CPU on AMD EPYC 9V74. Build from the archive root. The following check is offline after installing dependencies. It regenerates both vector plots and checks all measured service verdicts against the product replay.

```sh
python -m pip install pandas==2.2.3 matplotlib==3.10.8 redis==5.2.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
make -C native
python src/verify_scale.py extension
python src/report_scale.py extension replay/figures
```

### Larger TPC-H joins and Figure 3

Load the DuckDB TPC-H extension as above. Allow several GB for temporary files. The generation script creates a temporary database per scale, checks each actual bag join against independently computed customer degrees and removes only the database it created. The binary files are pairs of unsigned bytes, one pair per customer in ascending ID order. No input beyond the extension is required.

```sh
python src/scale_tpch.py replay/degrees
python src/large_blocks.py replay/degrees replay
python src/phase_native.py replay/degrees replay
cmp extension/blocks.csv replay/blocks.csv
```

The block scan computes all 36 settings per scale, with optimal, largest-first and smallest-first plans. The native benchmark computes all scores through each cap, without plan reconstruction. It uses residue zero and the four original order-window pairs. Each recorded menu is checked at every budget, including paired implementations where present. Cases above 2,049 keys at SF10 use only the budget band. Array sizes measure the four live DP buffers, excluding input and output arrays. Costs in the band implementation must be positive. The generic Python scan supports zero charges. Runtime samples are host-dependent. The two TPC-H scale experiments are research replays and do not report TPC benchmark scores.

### Product linkage, Figure 4 and Table 7

```sh
curl -fL https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip -o goods.zip
python src/goods.py goods.zip replay
cmp extension/products.csv replay/products.csv
python src/prefix_gate.py replay/goods.npz bibliography.zip replay/gate.json
cmp extension/gate.json replay/gate.json
```

The source ZIP hash is checked automatically. For offline product experiments, replace goods.zip in the Python command with extension/goods.npz. The compact input contains per-destination weights, the first 16 candidate ranks per source and hidden labels for the oracle. No product descriptions are needed for this path. The optional prefix test also requires the DBLP–ACM ZIP. It counts sufficient certificates only for tasks requiring a second round. A fallback is a request to compute the exact solution. The strict count reports a reduction relative to Envelope.

The server is a separate process bound to loopback. The compact binary protocol sends one request per batch, with a four-byte key for each pair. Timing includes the planner and decoding. The server injects 0, 2 or 10 ms per batch. No cross-region network is involved. Method and task order are shuffled. The Redis replay reuses the zero-delay schedule without injecting any delay. It expects a local Redis executable and starts an isolated temporary instance with persistence disabled, using one MGET per batch. Redis 6.2.14 and the pure Python parser in redis-py 5.2.1 were used. Set REDIS_SERVER to an executable path if redis-server is outside PATH. The reference Linux executable was bundled with the redislite 6.2.912183 wheel. No external database credentials are used.

```sh
python src/redis_probe.py replay replay
python src/report_scale.py replay replay/figures
```

For a stand-alone Redis run use "python src/redis_probe.py extension replay". The report on a fresh replay directory needs the native, block, product and service outputs. Runtime comparisons use medians of three measurements per task, then arithmetic means over 96 tasks. The logs for the two services cover the same 24 full groups, crossed with four caps.
