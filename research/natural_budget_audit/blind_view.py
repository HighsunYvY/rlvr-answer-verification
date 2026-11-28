"""Display only blinded questions and full responses, without scores or reference answers."""

import json
import sys
from study_paths import NATURAL_WORK

ds = NATURAL_WORK / sys.argv[1]
lo, hi = map(int, sys.argv[2:4])
for ln in (ds / "review.jsonl").open():
    r = json.loads(ln)
    if lo <= r["i"] <= hi:
        print(f"[{r['i']}] Q {r['question']}\nA {r['completion']}\n")
