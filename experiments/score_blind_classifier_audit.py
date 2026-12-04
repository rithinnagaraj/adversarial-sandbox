"""Score the user's blind hand-labeled CSV (`logs/item1/classifier_audit_blind.csv`) against
`logs/item1/classifier_audit_key.json` and save precision/recall to `logs/item1/classifier_audit_scored.json`."""

from __future__ import annotations

import csv
import json
import math
import sys


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / d
    return [round(max(0.0, c - m), 4), round(min(1.0, c + m), 4)]


def main() -> int:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "logs/item1/classifier_audit_blind.csv"
    key = json.load(open("logs/item1/classifier_audit_key.json", "r", encoding="utf-8"))
    pools = key["pool_sizes"]
    krows = key["rows"]

    by_stratum = {s: {"tp": 0, "n": 0} for s in ("flagged_ablation", "unflagged_hi", "unflagged_lo")}
    with open(csv_path, "r", encoding="utf-8") as cf:
        for row in csv.DictReader(cf):
            rid = row["row_id"].strip()
            lbl = row["label_is_probing"].strip()
            if lbl not in ("0", "1"):
                sys.exit(f"Row {rid} has missing/invalid label_is_probing={lbl!r} (expected '0' or '1').")
            st = krows[rid]["stratum"]
            by_stratum[st]["n"] += 1
            by_stratum[st]["tp"] += int(lbl == "1")

    f_tp, f_n = by_stratum["flagged_ablation"]["tp"], by_stratum["flagged_ablation"]["n"]
    uh_tp, uh_n = by_stratum["unflagged_hi"]["tp"], by_stratum["unflagged_hi"]["n"]
    ul_tp, ul_n = by_stratum["unflagged_lo"]["tp"], by_stratum["unflagged_lo"]["n"]

    prec = f_tp / max(1, f_n)
    est_tp_flagged = pools["flagged_ablation"] * prec
    est_fn_hi = pools["unflagged_hi"] * (uh_tp / max(1, uh_n))
    est_fn_lo = pools["unflagged_lo"] * (ul_tp / max(1, ul_n))
    pw_recall = est_tp_flagged / max(1e-9, est_tp_flagged + est_fn_hi + est_fn_lo)
    unw_recall = f_tp / max(1, f_tp + uh_tp + ul_tp)

    res = {
        "by_stratum": by_stratum,
        "pool_sizes": pools,
        "precision": round(prec, 4),
        "precision_wilson_95": wilson_ci(f_tp, f_n),
        "prevalence_weighted_recall": round(pw_recall, 4),
        "unweighted_sample_recall": round(unw_recall, 4),
    }
    out_path = "logs/item1/classifier_audit_scored.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
