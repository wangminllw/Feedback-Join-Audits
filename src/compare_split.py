import csv
import collections
import sys
import json

R = list(csv.DictReader(open(sys.argv[1])))
print(
    json.dumps(
        {
            k: [
                sum(int(x[k]) for x in R),
                dict(
                    sorted(
                        collections.Counter(int(x["split_reads"]) - int(x[k]) for x in R).items()
                    )
                ),
            ]
            for k in ["split_reads", "reactive_reads", "aligned_reads", "relaxed_reads"]
        },
        sort_keys=True,
        indent=1,
    )
)
