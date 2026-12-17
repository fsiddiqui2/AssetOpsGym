"""Does the corrected LoRA handle fault timings it never saw?

The gym with 20 more variants: the suite's eight faulty scenarios
with onset days and fault speeds that no training variant has.
Fixed before any run on them.

    python t12/held_out.py --port 8010      # serve the gym
    python t12/held_out.py --list           # the ids
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import uvicorn

from assetopsgym.server.app import app
from assetopsgym.server.scenarios import SUITE, VARIANTS

# scenario, onset day, days from onset to trip
TIMINGS = (
    ("cf_fast", 5, 7), ("cf_fast", 28, 9), ("cf_fast", 45, 7),
    ("rl_fast", 10, 9), ("rl_fast", 23, 7), ("rl_fast", 42, 9),
    ("cw_parts_wait", 10, 25), ("cw_parts_wait", 27, 28),
    ("rl_no_skill", 6, 19), ("rl_no_skill", 23, 21),
    ("rl_no_skill", 37, 19),
    ("rl_masked_by_blips", 18, 11),
    ("rl_masked_by_blips", 33, 14),
    ("cf_noshow", 10, 19), ("cf_noshow", 28, 14),
    ("cf_remote_crew", 10, 19), ("cf_remote_crew", 28, 14),
    ("cf_incipient_defer", 10, 55),
    ("cf_incipient_defer", 24, 40),
    ("cf_incipient_defer", 28, 50),
)


def variants() -> list:
    base = {v.scenario: v for v in SUITE if v.id.endswith(".base")}
    seen = {x for v in SUITE if v.mode
            for x in (("on", v.onset_day), ("pf", v.pf_days))}
    for _, on, pf in TIMINGS:
        if ("on", on) in seen or ("pf", pf) in seen:
            raise ValueError(f"({on}, {pf}) is in the suite")
    return [replace(base[s], id=f"{s}.held_on{on}_pf{pf}",
                    onset_day=on, pf_days=pf, held_out=True)
            for s, on, pf in TIMINGS]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        print(*(v.id for v in variants()))
    else:
        VARIANTS.update({v.id: v for v in variants()})
        uvicorn.run(app, port=a.port)
