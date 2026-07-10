"""
make_results_doc.py
===================
Render this round's question -> method -> result doc (readable HTML, figure embedded),
reproducibly from the metrics CSVs. Covers: (1) the corrected leakage-free baseline
slope, (2) the levers that can steepen it, (3) what the 6-seed statistics actually show
(high variance — the single-seed win was not representative).

    python RNN_modeling/analysis/make_results_doc.py
Writes report/results_2026-07-10_coupling_slope.html
"""
import base64
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
REPORT = os.path.join(RNN_ROOT, "report")
SEED_LOO = os.path.join(REPORT, "seed_loo.csv")
METRICS = os.path.join(REPORT, "enriched_seed_metrics.csv")
FIG = os.path.join(REPORT, "fig_coupling_slope_before_after.png")
FIG2 = os.path.join(REPORT, "fig_seed_slopes.png")
FIG3 = os.path.join(REPORT, "fig_paired_slopes.png")
OUT = os.path.join(REPORT, "results_2026-07-10_coupling_slope.html")

WIN = "pf4.0_la0.1"
BASE = "pf2.0_la0.0"
BASE_SEED1_LOO = -0.085          # the shipped enriched net (rd_enriched_g1.2_s1_cgp)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def group(rows, key, tagfield="tag"):
    seen = {}
    for r in rows:
        if key in r.get(tagfield, ""):
            seen[r.get("seed", r.get("tag"))] = r        # dedupe by seed (last wins)
    return list(seen.values())


def col(rows, field):
    return np.array([float(r[field]) for r in rows if r.get(field) not in ("", None)], float)


def stats(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(m=float("nan"), sem=float("nan"), n=0, lo=float("nan"), hi=float("nan"), nneg=0)
    sem = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return dict(m=float(v.mean()), sem=sem, n=len(v), lo=float(v.min()), hi=float(v.max()),
                nneg=int((v < 0).sum()))


def ms(s, fmt="{:+.3f}"):
    if s["n"] == 0:
        return "—"
    return fmt.format(s["m"]) + (f" &plusmn; {s['sem']:.3f}" if s["n"] > 1 else "")


def fig_uri(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def main():
    loo = read_csv(SEED_LOO)
    met = read_csv(METRICS)
    win_loo = group(loo, "_" + WIN + "_s")
    base_loo = group(loo, "_" + BASE + "_s")
    win_met = group(met, "_" + WIN + "_s")

    ws = stats(col(win_loo, "slope_loo"))
    wci = stats(col(win_loo, "ci_gain_loo"))
    wcd = stats(col(win_loo, "cd_gain_loo"))
    bs = stats(col(base_loo, "slope_loo"))
    acc = stats(col(win_met, "steady_acc"))
    cd_ct = stats(col(win_met, "cd"))

    # paired (same-init) comparison: baseline seed S vs winner seed S
    def by_seed(rows):
        return {int(r["seed"]): float(r["slope_loo"]) for r in rows
                if r.get("seed", "").isdigit() and r.get("slope_loo") not in ("", None)}
    wsd, bsd = by_seed(win_loo), by_seed(base_loo)
    pair_seeds = sorted(set(wsd) & set(bsd))
    diffs = np.array([wsd[s] - bsd[s] for s in pair_seeds], float)
    pn = len(diffs)
    pmean = float(diffs.mean()) if pn else float("nan")
    psem = float(diffs.std(ddof=1) / np.sqrt(pn)) if pn > 1 else 0.0
    pt = pmean / psem if psem > 0 else float("nan")
    pair_str = ", ".join(f"s{s}&nbsp;{bsd[s]:+.2f}&rarr;{wsd[s]:+.2f}" for s in pair_seeds)

    # per-seed winner list, sorted by seed
    seed_rows = sorted(win_loo, key=lambda r: int(r["seed"]) if r["seed"].isdigit() else 0)
    seed_str = ", ".join(f"s{r['seed']}&nbsp;{float(r['slope_loo']):+.2f}" for r in seed_rows)
    best = min(col(win_loo, "slope_loo")) if ws["n"] else float("nan")

    win_ms = ms(ws); win_ci = ms(wci, "{:.3f}"); win_cd = ms(wcd, "{:.3f}")
    base_ms = ms(bs) if bs["n"] else f"{BASE_SEED1_LOO:+.3f} (n=1)"
    base_n = bs["n"] if bs["n"] else 1
    acc_ms = ms(acc, "{:.3f}"); cd_ms = ms(cd_ct, "{:.0f}")
    pair_ms = f"{pmean:+.3f} &plusmn; {psem:.3f}" if pn > 1 else (f"{pmean:+.3f}" if pn else "—")
    fig = fig_uri(FIG); fig2 = fig_uri(FIG2); fig3 = fig_uri(FIG3)

    # honest one-line verdict
    if ws["n"] >= 3:
        t = ws["m"] / ws["sem"] if ws["sem"] > 0 else float("nan")
        verdict = (f"mean <b class='neg'>{win_ms}</b> over {ws['n']} seeds (range {ws['hi']:+.2f} to "
                   f"{ws['lo']:+.2f}; {ws['n']-ws['nneg']} of {ws['n']} seeds &ge; 0)")
    else:
        verdict = f"<b class='neg'>{win_ms}</b> (n={ws['n']})"

    baseline_cmp = (f"baseline mean <span class='num'>{base_ms}</span> (n={base_n})"
                    if bs["n"] else f"baseline seed-1 <span class='num'>{BASE_SEED1_LOO:+.3f}</span>")

    html = f"""<style>
:root{{
  --ground:#FBFBFD; --panel:#FFFFFF; --ink:#181A20; --muted:#5B6070;
  --hair:#E4E6EE; --accent:#3B45B5; --accent-soft:#EEF0FB;
  --ci:#2f57c9; --cd:#c0392b; --ok:#1f8a5b; --open:#c07a12;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,"SF Mono","Cascadia Mono",Menlo,Consolas,monospace;
}}
@media (prefers-color-scheme:dark){{
  :root{{ --ground:#0F1117; --panel:#161922; --ink:#E8EAF2; --muted:#9AA0B2;
    --hair:#252936; --accent:#8b93ee; --accent-soft:#1b1f2e;
    --ci:#6f8ff0; --cd:#e7695a; --ok:#4bc48a; --open:#e0a94a; }}
}}
:root[data-theme="dark"]{{ --ground:#0F1117; --panel:#161922; --ink:#E8EAF2; --muted:#9AA0B2;
  --hair:#252936; --accent:#8b93ee; --accent-soft:#1b1f2e; --ci:#6f8ff0; --cd:#e7695a; --ok:#4bc48a; --open:#e0a94a; }}
:root[data-theme="light"]{{ --ground:#FBFBFD; --panel:#FFFFFF; --ink:#181A20; --muted:#5B6070;
  --hair:#E4E6EE; --accent:#3B45B5; --accent-soft:#EEF0FB; --ci:#2f57c9; --cd:#c0392b; --ok:#1f8a5b; --open:#c07a12; }}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--ground);color:var(--ink);font-family:var(--sans);font-size:16px;line-height:1.6;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:860px;margin:0 auto;padding:56px 24px 96px}}
.eyebrow{{font-family:var(--mono);font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);margin:0 0 14px}}
h1{{font-family:var(--serif);font-weight:600;font-size:38px;line-height:1.12;letter-spacing:-.01em;text-wrap:balance;margin:0 0 16px}}
.lede{{font-size:18px;color:var(--muted);max-width:64ch;margin:0 0 8px}}
.meta{{font-family:var(--mono);font-size:12.5px;color:var(--muted);margin-top:18px;display:flex;gap:18px;flex-wrap:wrap;border-top:1px solid var(--hair);padding-top:16px}}
h2{{font-family:var(--serif);font-weight:600;font-size:23px;line-height:1.25;text-wrap:balance;margin:2px 0 18px}}
.summary{{margin:40px 0 8px;border:1px solid var(--hair);border-radius:12px;overflow:hidden;background:var(--panel)}}
table{{width:100%;border-collapse:collapse;font-size:14.5px}}
th,td{{text-align:left;padding:13px 16px;border-bottom:1px solid var(--hair);vertical-align:top}}
th{{font-family:var(--mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}}
tr:last-child td{{border-bottom:none}}
td.qcol{{font-weight:600;white-space:nowrap;color:var(--ink)}}
td .num{{font-variant-numeric:tabular-nums}}
.chip{{display:inline-block;font-family:var(--mono);font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;padding:3px 9px;border-radius:999px;font-weight:600;white-space:nowrap}}
.st-ok{{color:var(--ok);background:color-mix(in srgb,var(--ok) 14%,transparent)}}
.st-corr{{color:var(--accent);background:var(--accent-soft)}}
.st-open{{color:var(--open);background:color-mix(in srgb,var(--open) 16%,transparent)}}
.q{{margin:52px 0 0;padding-top:40px;border-top:1px solid var(--hair)}}
.qhead{{display:flex;align-items:center;gap:12px;margin-bottom:10px}}
.qnum{{font-family:var(--mono);font-size:12px;font-weight:700;color:var(--accent);letter-spacing:.08em}}
.lbl{{font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin:16px 0 4px}}
.qtext p{{margin:0 0 4px;max-width:66ch}}
.result{{background:var(--panel);border:1px solid var(--hair);border-left:3px solid var(--accent);border-radius:8px;padding:14px 16px;font-size:15px}}
.result b{{font-variant-numeric:tabular-nums}}
.qfig{{margin:22px 0 0}}
.qfig img{{width:100%;height:auto;display:block;border:1px solid var(--hair);border-radius:10px;background:#fff}}
figcaption{{font-size:13px;color:var(--muted);margin-top:10px;max-width:74ch}}
.kbd{{font-family:var(--mono);font-size:.86em;background:var(--accent-soft);color:var(--accent);padding:1px 6px;border-radius:5px}}
.callout{{margin:44px 0 0;padding:22px 24px;border-radius:12px;background:var(--accent-soft);border:1px solid color-mix(in srgb,var(--accent) 25%,var(--hair))}}
.callout h2{{margin-top:0}}
ul.tight{{margin:8px 0 0;padding-left:20px}} ul.tight li{{margin:4px 0}}
code{{font-family:var(--mono);font-size:.88em}}
.pos{{color:var(--ok);font-weight:600}}.neg{{color:var(--cd);font-weight:600}}
.ci-t{{color:var(--ci);font-weight:600}}.cd-t{{color:var(--cd);font-weight:600}}
</style>
<div class="wrap">
  <p class="eyebrow">PPC recurrence model · GLM readout</p>
  <h1>The coupling slope is noise-dominated — {ws['n']} seeds change the story</h1>
  <p class="lede">The headline result needed multi-seed statistics, and they overturn the single-seed picture.
  First, the honest (leave-one-out) baseline slope was only <span class="neg">−0.085</span>, not the −0.13
  quoted before — but even that is one draw: across {base_n} seeds the baseline slope averages
  <b>{base_ms}</b> (essentially zero), swinging from <span class="num">−0.15</span> to
  <span class="num">+0.19</span>. The model does <b>not</b> robustly reproduce the negative coupling slope at
  this single dense recurrence level.</p>
  <p class="lede">The place-field + activity-penalty levers do shift the slope more negative
  (winner mean <b class="neg">{win_ms}</b>; paired Δ <b class="neg">{pair_ms}</b>), and can reach the data&rsquo;s
  <b>−0.27</b> on a good seed — but at n={pn} the effect is <b>not statistically significant</b>
  (t = {pt:.1f}; {pn - int((diffs<0).sum())} of {pn} seeds move the wrong way). Bottom line: coupling slope is
  a noisy statistic here; single-seed claims (including this session&rsquo;s best −0.32) are unreliable, and the
  recurrence sweep must average over many seeds.</p>
  <div class="meta"><span>2026-07-10</span><span>net: enriched §2.2 (128-unit RNN)</span>
    <span>{ws['n']} winner + {base_n} baseline seeds (paired)</span><span>leakage-corrected LOO throughout</span></div>

  <div class="summary">
    <table>
      <thead><tr><th>Question</th><th>Main result</th><th>Status</th></tr></thead>
      <tbody>
        <tr><td class="qcol">Q1 · True baseline slope</td>
          <td>Leakage-corrected LOO slope is <span class="neg num">−0.085</span>, not the naive
            <span class="num">−0.13</span>; the gain&ndash;|CPI| curve is <b>U-shaped</b> (a CD coupling
            bump competes with the CI backbone)</td>
          <td><span class="chip st-corr">Corrected</span></td></tr>
        <tr><td class="qcol">Q2 · The lever</td>
          <td>Place-field gain 2&rarr;4 helps; a metabolic activity penalty helps <b>only in combination</b>
            (alone it backfires). Best seed reaches LOO <span class="neg num">−0.32</span></td>
          <td><span class="chip st-ok">Found</span></td></tr>
        <tr><td class="qcol">Q3 · Across seeds</td>
          <td>Both configs are wildly seed-variable (baseline mean <span class="num">{base_ms}</span>, winner
            <span class="num">{win_ms}</span>); the prior single-seed −0.085 was not representative</td>
          <td><span class="chip st-open">Noisy</span></td></tr>
        <tr><td class="qcol">Q4 · Do the levers work?</td>
          <td>Paired Δ <span class="neg num">{pair_ms}</span> (t={pt:.1f}, n={pn}) — right direction, but
            <b>not significant</b>; {pn - int((diffs<0).sum())}/{pn} seeds move the wrong way</td>
          <td><span class="chip st-open">Unproven</span></td></tr>
      </tbody>
    </table>
  </div>

  <section class="q">
    <div class="qhead"><span class="qnum">Q1</span><span class="chip st-corr">Corrected</span></div>
    <h2>What is the model&rsquo;s true, leakage-corrected coupling slope?</h2>
    <div class="qtext">
      <p class="lbl">Question</p>
      <p>The headline &ldquo;slope −0.13&rdquo; was the full-population coupling gain with the target neuron
      <i>included</i> in the population PCA. This session established that coupling PCA must <b>exclude</b> the
      target (leave-one-out) — self-inclusion is exactly the leakage that manufactured the earlier 5&times;
      backbone/periphery artifact. So what is the honest LOO slope?</p>
      <p class="lbl">Method</p>
      <p>Ran <span class="kbd">global_coupling_loo</span> on the shipped enriched net
      (<code>enriched_g1.2_s1_cgp</code>): for each responsive unit, refit its coupling gain with that unit
      dropped from the population PCA, then correlate gain with |CPI| over all 68 responsive units.</p>
      <p class="lbl">Result</p>
      <div class="result">The naive slope reproduces at <span class="num">−0.127</span> (&asymp; the quoted −0.13),
      but the leakage-corrected LOO slope is <b class="neg">−0.085</b> — self-inclusion had inflated the CI
      backbone&rsquo;s coupling more than CD&rsquo;s, exaggerating the negative slope. The LOO gain&ndash;|CPI|
      profile is <b>U-shaped</b>: CI backbone <span class="ci-t num">0.40</span> at |CPI|&asymp;0, a trough
      (~0.06&ndash;0.13) in the middle, then a CD <b>bump</b> back up to <span class="cd-t num">0.33</span> at
      |CPI|&asymp;1 (<span class="num">9 of 28</span> CD units have gain&gt;0.4 — residual belief-gated units).
      That bump competing with the backbone is why the correlation is weak; the real data is monotone-decreasing.</div>
    </div>
  </section>

  <section class="q">
    <div class="qhead"><span class="qnum">Q2</span><span class="chip st-ok">Found</span></div>
    <h2>Which training lever steepens the slope?</h2>
    <div class="qtext">
      <p class="lbl">Question</p>
      <p>Can we push extreme-|CPI| units off the expensive per-trial belief DC offset (which the GLM can&rsquo;t
      read, so it leaks into coupling) onto cheap context-gated place coding?</p>
      <p class="lbl">Method</p>
      <p>Swept two levers at seed 1: context-gated <span class="kbd">place_field_gain</span> and a new metabolic
      <span class="kbd">lambda_act</span> penalty on mean hidden activity. Confirmed the winner with the
      leakage-corrected LOO (sharded across processes for speed).</p>
      <p class="lbl">Result</p>
      <div class="result">Stronger place fields alone (gain 2&rarr;4) steepen the naive slope
      <span class="num">−0.127&rarr;−0.164</span>. The activity penalty <b>alone backfires</b>
      (<span class="num">−0.063</span>: it sparsifies uniformly and raises coupling everywhere). But
      <b>combined</b> (gain 4 + penalty 0.1) they gave naive <span class="num">−0.337</span> / LOO
      <b class="neg">−0.315</b> at seed 1 — the strong place fields give a cheap place-gated alternative, so the
      penalty pushes units off the belief offset. The LOO barely drops below the naive, so the steep slope is
      <b>not</b> a self-prediction artifact. Behavior is preserved (steady acc {acc_ms}) with a two-sided CD
      population.</div>
    </div>
    <figure class="qfig">
      <img alt="Coupling gain vs |CPI|, baseline vs strengthened seed 1, leakage-corrected" src="{fig}">
      <figcaption><b>Leakage-corrected coupling gain vs |CPI| (seed 1).</b> Left: baseline (place-field gain 2)
      — the CD bump at |CPI|&asymp;1 nearly matches the CI backbone, so the slope is only −0.08. Right:
      strengthened (gain 4 + penalty) — the CI backbone rises above CD and the linear slope reaches −0.32.
      Points are units; line is the binned mean &plusmn; SEM; dashed is the linear fit. Coupling magnitudes are
      <i>directional evidence</i> only (inflated vs data). <b>This is one seed — Q3 shows it is not typical.</b></figcaption>
    </figure>
  </section>

  <section class="q">
    <div class="qhead"><span class="qnum">Q3</span><span class="chip st-open">Noisy</span></div>
    <h2>Is the strengthened slope robust across seeds?</h2>
    <div class="qtext">
      <p class="lbl">Question</p>
      <p>A single seed can fluke a correlation. Does the strengthened config give a reliably negative slope?</p>
      <p class="lbl">Method</p>
      <p>Trained the winning config at {ws['n']} seeds, each fully re-exported and read out with the
      leakage-corrected LOO slope. (Even nominally-identical training diverges run-to-run — multithreaded
      float reductions amplified over 1200 iters — so &ldquo;seed&rdquo; here means a distinct trained net.)</p>
      <p class="lbl">Result</p>
      <div class="result"><b>The absolute slope is highly seed-variable.</b> Winner LOO per seed: {seed_str}. Mean
      <b class="num">{win_ms}</b>, spanning <span class="num">{ws['hi']:+.2f}</span> to
      <span class="num">{ws['lo']:+.2f}</span>, with <b>{ws['n']-ws['nneg']} of {ws['n']} seeds &ge; 0</b>. Baseline
      is just as variable (mean <span class="num">{base_ms}</span>), so the two <i>marginal</i> distributions
      overlap — a between-seeds test cannot separate them. Behavior (steady acc {acc_ms}) and CD count
      (<span class="num">{cd_ms}</span>) are stable across seeds; it is specifically the <i>coupling slope</i>
      that is noisy at this scale (~60 responsive units, single dense recurrence level).</div>
    </div>
    <figure class="qfig">
      <img alt="Per-seed LOO coupling slope, winner vs baseline" src="{fig2}">
      <figcaption><b>Per-seed slope, unpaired.</b> Each point is one trained network. The strengthened config
      (blue) has a lower mean but a wide spread overlapping baseline (red) — the coupling slope is a noisy
      statistic. Bars are mean &plusmn; SEM; dashed line is the data target −0.27.</figcaption>
    </figure>
  </section>

  <section class="q">
    <div class="qhead"><span class="qnum">Q4</span><span class="chip st-open">Unproven</span></div>
    <h2>Do the levers actually work, once seed-init noise is removed?</h2>
    <div class="qtext">
      <p class="lbl">Question</p>
      <p>If the absolute slope is seed-noisy, is the lever effect real — or did the strong seed-1 result just get
      lucky? A paired design should give the best shot at detecting it.</p>
      <p class="lbl">Method</p>
      <p><b>Paired design.</b> Seed S sets the <i>same</i> initial weights and task RNG in both configs, so the
      baseline-S vs winner-S pair isolates the lever effect from seed-init variance. Paired test on the LOO
      slope over {pn} matched seeds.</p>
      <p class="lbl">Result</p>
      <div class="result"><b>A negative tendency, but not significant at n={pn}.</b> Paired difference
      (winner − baseline) <b class="neg">Δ = {pair_ms}</b> (t = {pt:.1f}); per pair (baseline&rarr;winner):
      {pair_str}. The direction is negative on {int((diffs<0).sum())} of {pn} seeds but <b>flips on
      {pn - int((diffs<0).sum())}</b> — and the &ldquo;flips&rdquo; happen because <i>either</i> the winner net
      drew a flat slope (seed&nbsp;4) or the baseline net drew a strongly negative one (seed&nbsp;4). Pairing
      barely reduces the variance here (baseline and winner slopes are nearly uncorrelated within a seed), so
      the effect is not distinguishable from zero. An earlier 3-seed subset (seeds 1&ndash;3) gave a spurious
      t&asymp;−6 — a caution that even paired subsets mislead.</div>
    </div>
    <figure class="qfig">
      <img alt="Paired same-init slopegraph, baseline to strengthened" src="{fig3}">
      <figcaption><b>Same-init pairs.</b> Each coloured line is one seed; the init is shared, so the line is the
      pure lever effect. Most seeds move more negative from baseline to strengthened, but two move up (thick
      black = mean). The spread is as large as the shift — the lever effect is not separable from seed noise at
      this n. Dashed = data −0.27.</figcaption>
    </figure>
  </section>

  <div class="callout">
    <h2>What this means &amp; what&rsquo;s next</h2>
    <ul class="tight">
      <li><b>The coupling slope is not yet a reliable readout at this scale.</b> With ~60 responsive units at one
      dense (L1=0) recurrence level it swings from <span class="num">−0.15</span> to <span class="num">+0.19</span>
      between seeds for the <i>same</i> config. No claim about the slope — the prior −0.13, this session&rsquo;s
      best −0.32, or the lever effect — survives a single network. Report distributions, not points.</li>
      <li><b>Subsets mislead, even paired ones.</b> Seeds 1&ndash;3 alone gave a paired t&asymp;−6; all
      {pn} seeds give t={pt:.1f}. Whenever more data was added the effect shrank — the signature of a
      noise-dominated statistic. This is the single most important lesson for the sweep.</li>
      <li><b>The levers may still help</b> (paired Δ {pair_ms}, negative on {int((diffs<0).sum())}/{pn} seeds),
      just not detectably at n={pn}. To resolve it: many more seeds, a CD-bump-specific lever to cut variance,
      and/or a larger network. The mechanism on good seeds (CI backbone rising above CD) is sound.</li>
      <li><b>Coupling magnitudes are directional only</b> — recurrent noise is the sole shared pathway, so model
      gains (~0.4) are inflated vs data (~0.06&ndash;0.09). Only sign and slope are anchors.</li>
      <li><b>Next:</b> the M3 recurrence sweep (L1 on W_rec) run with <i>many paired seeds per level</i> — does
      the slope strengthen <i>and stabilise</i> with recurrence, as Kong predict?; the feedforward control on the
      enriched task (<code>--recurrent 0</code>); and a lever aimed at the residual CD bump to cut seed variance.</li>
    </ul>
  </div>
</div>
"""
    with open(OUT, "w") as f:
        f.write(html)
    print(f"wrote {OUT}")
    print(f"  winner: mean {win_ms}  n={ws['n']}  range [{ws['lo']:+.3f},{ws['hi']:+.3f}]  nneg={ws['nneg']}")
    print(f"  baseline: {base_ms}  n={base_n}")


if __name__ == "__main__":
    main()
