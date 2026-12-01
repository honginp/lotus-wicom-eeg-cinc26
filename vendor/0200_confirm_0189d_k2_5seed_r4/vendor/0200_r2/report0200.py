"""0200 report (rnd 2026-11-05 UTC+8): summary_0200.md/.txt (disclosure first; t0/window; Q9 PhysioNet estimate)."""
from __future__ import annotations

import core0200 as c

VERSION = "0200 report 1.0.0"


def _f(x, nd=4):
    if x is None:
        return "NA"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def _ci(v):
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        return "NA"
    return f"[{_f(v[0])}, {_f(v[1])}]"


def write_summary(out, loo):
    L = [c.POSTHOC, "", "# 0200 confirm_0189d -- pre-registered confirmation (post-hoc optimistic)", "",
         f"- F-B REF SSM {out['ref']['ssm']:.6f} (pinned {out['ref']['pinned']:.15f})",
         f"- chosen candidate (rule iii): **{out['chosen_candidate']}**",
         f"- softgate: HOLD iff c1>0 OR c3>0 (rule as relayed by Head); reference WIN iff delta>0 and lo80>0",
         f"- K2 vs K1: {out['choice_K2_vs_K1']['rule']}",
         f"- bootstrap: n_boot {c.N_BOOT}, seed {c.BOOT_SEED}, impute_half; CI80+CI90 only",
         f"- window: SWAD cells print `{c.window_print()}` (no per-fold t0)",
         f"- ENSP: {out['ENSP']['status']} ({out['ENSP']['reason']})",
         f"- vs 0189d A1: descriptive only, enters_verdict={out['vs_0189d_A1_descriptive'].get('enters_verdict')}",
         "",
         "| row | kind | window | SSM | I0006 | I0002 | S0001 | delta vs F-B | CI80 | dS0001 | c1 | c3 | "
         "verdict (rule as relayed by Head) | reference WIN/KILL |",
         "|" + "---|" * 14]
    for n, r in out["rows"].items():
        a = r["auroc_age"]
        L.append(f"| {n} | {r['kind']} | {r['window_I0006_I0002_S0001']} | {r['ssm']:.4f} | {a['I0006']:.4f} | "
                 f"{a['I0002']:.4f} | {a['S0001']:.4f} | {_f(r['delta_ssm'])} | {_ci(r['ci80'])} | {_f(r['dS0001'])} | "
                 f"{_f(r.get('c1'))} | {_f(r.get('c3'))} | {r['verdict_relayed']} | {r['verdict_reference']} |")
    L += ["", "Contrasts (paired, same draws):", "",
          "| contrast | delta SSM | CI80 | CI90 | dS0001 | dS0001 CI80 |", "|---|---|---|---|---|---|"]
    for k, ct in out["contrasts"].items():
        L.append(f"| {k} | {_f(ct['delta_ssm'])} | {_ci(ct['ci80'])} | {_ci(ct['ci90'])} | "
                 f"{_f(ct['per_site_delta']['S0001']['point'])} | {_ci(ct['per_site_delta']['S0001']['ci80'])} |")
    L += ["", f"Choice K2 vs K1: {out['choice_K2_vs_K1']}", "",
          "LOO / greedy / exhaustive k* (I0002, S0001; k=0 if delta<=0):"]
    for cell, sites in loo.items():
        for s, blk in sites.items():
            L.append(f"- {cell} @ {s}: delta={_f(blk['delta'])} net_pairs={blk['net_pairs']} "
                     f"greedy.any.k={blk['greedy']['any']['k']} exhaustive.any.k="
                     f"{blk['exhaustive'].get('any', {}).get('k')}")
    ph = out["physionet_estimate"]
    L += ["", "## PhysioNet size/time estimate (Q9; from sealed 0189d/0150 code, no 0189d results)",
          f"- 13 enc + 13 heads: ~{ph.get('total_mb_f32')} MB float32; ~{ph.get('sec_per_night_cpu_omp4')} s/night "
          f"(CPU OMP4, no AMP)",
          f"- 1x SWAD-averaged encoder: ~{ph.get('also_1x_swad_averaged_enc_mb_f32')} MB",
          f"- assumptions: {ph.get('assumptions')}", "",
          "All locked-candidate vs-F-B numbers are OPTIMISTIC (candidates named after earlier descriptive work)."]
    md = "\n".join(L) + "\n"
    c.write_text_once(c.P("results", "summary_0200.md"), md)
    c.write_text_once(c.P("results", "summary_0200.txt"),
                      md.replace("| ", "").replace(" |", "  ").replace("|", ""))
    return md
