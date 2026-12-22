import csv
import statistics as s
import sys

R = list(csv.DictReader(open(sys.argv[1])))


def summary(R):
    A = lambda c: sum(int(x[c]) for x in R)
    return (
        len(R),
        *[A(k) for k in "first hits fixed early local envelope feedback".split()],
        sum(int(x["feedback"]) < int(x["local"]) for x in R),
        sum(int(x["count"]) <= int(x["B"]) * int(x["cap_per_source"]) for x in R),
        max([int(x["full"]) for x in R] + [0]),
        *[s.median(int(x[c]) for x in R) for c in ["fixed_us", "feedback_us"]],
    )


print(
    "Group: (tasks, first, hits, fixed, early, Local, Envelope, Exact, wins vs Local, approvals, max pairs, median fixed us, median final us)"
)
for k in "1", "4", "16":
    T = [x for x in R if x["rank"] == k]
    print(
        "k",
        k,
        summary(T),
        "wins vs Envelope",
        sum(int(x["feedback"]) < int(x["envelope"]) for x in T),
    )
    for r in "1", "2", "3", "4":
        print("rate", r, summary([x for x in T if x["cap_per_source"] == r]))
for n in ["8", "32", "128", "0"]:
    print("size", n, summary([x for x in R if x["rank"] == "1" and x["size"] == n]))
