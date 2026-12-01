"""Write NOTE-style official summary under ROOT B (write-once). Readable sentences."""
from __future__ import annotations

import json
from pathlib import Path

import core_k25 as c


def write_report(score: dict) -> str:
    off = score["official_median5"]["K2"]
    mean5 = score["exploratory_mean5"]["K2"]
    pole = score["vs_702_5seed_pole"]
    per = score["per_seed"]["K2"]
    lines = [
        f"# {c.EXP} official summary",
        "",
        "Official 5-seed K2 is the median of the five per-seed SSM values, the same construction as the locked 702 pin.",
        "Site medians are labeled as site medians. Official SSM is not half of the two site medians.",
        "Official poin is half of official SSM plus official S0001 (the median of the five per-seed S0001 values).",
        "Per-seed K2 is the locked Q4 rule applied on one seed: a 6-encoder ensemble for K1 and for B3, then half-impute plus half-impute.",
        "The 0200 optimistic naming caveat still applies.",
        "",
        "## Official 5-seed median (K2)",
        f"- SSM: {off['official_5seed_median_SSM']}",
        f"- S0001: {off['official_5seed_median_S0001']}",
        f"- poin: {off['official_5seed_poin']}",
        f"- site median I0002: {off['site_medians']['I0002']} (site median, not official SSM)",
        f"- site median I0006: {off['site_medians']['I0006']} (site median, not official SSM)",
        f"- half of the two site medians (descriptive only): {off['half_of_I0002_I0006_site_medians']}",
        "",
        "## Per-seed K2 (I0002 / I0006 / S0001 / SSM / poin)",
    ]
    for s in c.SEEDS_ALL:
        r = per[str(s)]
        lines.append(
            f"- seed {s}: I0002={r['I0002']} I0006={r['I0006']} S0001={r['S0001']} "
            f"SSM={r['SSM']} poin={r['poin']}"
        )
    lines += [
        "",
        "## Exploratory mean5 (K2) — night-pool then AUROC once; not official",
        f"- I0002: {mean5['I0002']}",
        f"- I0006: {mean5['I0006']}",
        f"- S0001: {mean5['S0001']}",
        f"- SSM: {mean5['SSM']}",
        f"- poin: {mean5['poin']}",
        "",
        "## Fair comparison vs the locked 702 5-seed pole only",
        "(702 seed 56 is not the opponent in this table.)",
        f"- 702 median SSM: {pole['median_SSM']}",
        f"- 702 median S0001: {pole['median_S0001']}",
        f"- 702 poin: {pole['poin']}",
        f"- 702 mean5 SSM pin: {pole['mean5_SSM_pin']}",
        f"- 702 mean5 site scores: {json.dumps(pole['mean5_site_scores'], sort_keys=True) if not isinstance(pole['mean5_site_scores'], dict) or 'UNSET' not in pole['mean5_site_scores'] else pole['mean5_site_scores']}",
        f"- official-protocol CI (mean5, only if all five 702 night vectors were present): {pole['CI_5seed_vs_702_5seed'] if not isinstance(pole['CI_5seed_vs_702_5seed'], dict) else json.dumps(pole['CI_5seed_vs_702_5seed'], sort_keys=True)}",
        "",
        "Out of scope for this package: K2 plus 702 ensemble, 220++, other board arms, official 0219 seed 58.",
        "",
    ]
    text = "\n".join(lines) + "\n"
    c.write_text_once(c.P_b("results", "SUMMARY_K25.md"), text)
    return text
