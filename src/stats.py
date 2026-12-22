"""Quick sanity stats for a directory of shards (traj/, mc/ or judge/)."""
import sys

import numpy as np

from common import read_jsonl, shard_files

recs = [r for f in shard_files(sys.argv[1]) for r in read_jsonl(f)]
print("records:", len(recs))
if "response" in recs[0]:
    print("accuracy:", np.mean([r["is_correct"] for r in recs]).round(3))
    print("frac using tool:", np.mean([r["n_tool_calls"] > 0 for r in recs]).round(3))
    print("avg tool calls:", np.mean([r["n_tool_calls"] for r in recs]).round(2))
    print("tool error rate:", (sum(r["tool_errors"] for r in recs) /
                               max(1, sum(r["n_tool_calls"] for r in recs))))
    print("\nSAMPLE RESPONSE:\n", recs[0]["response"])
if "mc" in recs[0]:
    nonfinal = [v for r in recs for v in r["mc"][:-1]]
    print("avg steps:", np.mean([len(r["steps"]) for r in recs]).round(2))
    print("non-final mc mean:", np.mean(nonfinal).round(3) if nonfinal else "n/a")
    print("non-final mc histogram (0,.25,.5,.75,1):",
          np.histogram(nonfinal, bins=[-.01, .125, .375, .625, .875, 1.01])[0].tolist()
          if nonfinal else "n/a")
    print("correct trajs with some step mc<0.5:",
          np.mean([any(v < 0.5 for v in r["mc"]) for r in recs if r["is_correct"]]).round(3))
if "judge" in recs[0]:
    print("judge mean:", np.mean([v for r in recs for v in r["judge"]]).round(3))
