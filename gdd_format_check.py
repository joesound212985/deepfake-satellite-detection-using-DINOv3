#!/usr/bin/env python3
"""Check A of GDD_FORMAT_PROTOCOL.md: same-format AUC and per-source rates of the GDD-trained models, from the saved
per-image scores. No inference. Writes gdd_format_metrics.json (refuses to overwrite)."""
import json, os, statistics as st, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; OUT = H / "gdd_format_metrics.json"
if OUT.exists(): sys.exit(f"{OUT.name} exists; not overwritten")
SEEDS = (42, 43, 44); SUBSETS = ("indomain", "crossgenerator", "crossdomain", "localization")
ext = lambda r: os.path.splitext(r["id"])[1].lower()
agg = lambda v: {"per_seed": v, "mean": st.mean(v), "std": st.stdev(v)}
res = {"protocol": "GDD_FORMAT_PROTOCOL.md", "score": "p_manip", "threshold": 0.5, "seeds": list(SEEDS), "subsets": {}}
for sp in SUBSETS:
    per = [json.load(open(H / f"cross_gddtrain_s{s}_gdd_{sp}_metrics.per_image.json")) for s in SEEDS]
    auc_all, auc_tif, groups = [], [], {}
    for d in per:
        auc_all.append(roc_auc_score([r["label"] for r in d], [r["p_manip"] for r in d]))
        t = [r for r in d if ext(r) == ".tif"]
        auc_tif.append(roc_auc_score([r["label"] for r in t], [r["p_manip"] for r in t]))
        for g in sorted({r["group"] for r in d}):
            x = [r for r in d if r["group"] == g]
            e = groups.setdefault(g, {"n": len(x), "label": x[0]["label"], "formats": sorted({ext(r) for r in x}), "rate": []})
            e["rate"].append(sum(r["p_manip"] >= 0.5 for r in x) / len(x))
    d = per[0]; t = [r for r in d if ext(r) == ".tif"]
    for g in groups.values(): g["rate_at_0.5"] = agg(g.pop("rate"))        # false-alarm rate (real) or detection rate (manipulated)
    fmt_real = lambda d_, e_: [r for r in d_ if r["label"] == 0 and ext(r) == e_]
    fa = {e_: agg([sum(r["p_manip"] >= 0.5 for r in fmt_real(dd, e_)) / len(fmt_real(dd, e_)) for dd in per])
          for e_ in sorted({ext(r) for r in d if r["label"] == 0})}
    res["subsets"][sp] = {"n": len(d), "n_tif_real": sum(r["label"] == 0 for r in t), "n_tif_manipulated": sum(r["label"] == 1 for r in t),
                          "auc_all": agg(auc_all), "auc_tif_only": agg(auc_tif), "false_alarm_real_by_format": fa, "groups": groups}
json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT.name)
