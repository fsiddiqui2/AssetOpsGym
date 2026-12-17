"""The T12 fix's training file: clean expert episodes plus
corrected ones (correct_agent.py, through build_sft.py).

    python t12/build_mix.py --clean t12_sft.jsonl --n-clean 60 \\
      --corrected corrections.jsonl -o mix.jsonl

Clean episodes that file a work order go first: only 129 of the
164 do. Every row gets the corrected rows' tool schemas, the ones
the gym serves now.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def files_order(row: dict) -> bool:
    return any(c["function"]["name"] == "create_work_order"
               for m in row["messages"]
               for c in m.get("tool_calls", []))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--n-clean", type=int, required=True)
    p.add_argument("--corrected", type=Path, required=True)
    p.add_argument("-o", "--out", type=Path, required=True)
    a = p.parse_args()
    clean, fixed = ([json.loads(x) for x in f.open()]
                    for f in (a.clean, a.corrected))
    rng = random.Random(0)
    rng.shuffle(clean)
    quiet = [r for r in clean if not files_order(r)][:a.n_clean // 5]
    busy = [r for r in clean if files_order(r)]
    rows = fixed + quiet + busy[:a.n_clean - len(quiet)]
    for r in rows:
        r["tools"] = fixed[0]["tools"]
    rng.shuffle(rows)
    with a.out.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    said = [m for r in rows for m in r["messages"]
            if m["role"] == "assistant"]
    print(json.dumps({
        "episodes": len(rows), "corrected": len(fixed),
        "with a work order": sum(map(files_order, rows)),
        "expert turns in corrected": sum(
            bool(m.get("train")) for m in said)}))


if __name__ == "__main__":
    main()
