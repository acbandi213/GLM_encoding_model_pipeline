"""
inject_phase1_report.py
=======================
Insert (or refresh) a "Phase 1 — analysis hardening" section into the one-page
HTML report, with the four phase1 figures base64-embedded. Reads the numbers from
report/phase1_results.pkl so the prose stays in sync with the driver.

Idempotent: the section is delimited by HTML comment markers and replaced in place
on re-run. Run AFTER analysis/phase1_hardening.py.

    python RNN_modeling/analysis/inject_phase1_report.py
"""
import os
import sys
import base64
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
REPORT = os.path.join(RNN_ROOT, 'report')
HTML = os.path.join(REPORT, 'rnn_results_report.html')

BEGIN = '<!-- PHASE1_BEGIN -->'
END = '<!-- PHASE1_END -->'


def data_uri(png_name):
    with open(os.path.join(REPORT, png_name), 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    return f'data:image/png;base64,{b64}'


def build_section(P):
    b = P['block']
    bl = P.get('block_loo', b)
    dr, df = P['dim_rec'], P['dim_ff']
    drr, dfr = P.get('dim_rec_resp'), P.get('dim_ff_resp')
    resp_txt = (f" (responsive-only {drr['participation_ratio']:.1f} vs {dfr['participation_ratio']:.1f})"
                if drr and dfr else "")
    ws = P.get('ws', {})
    les = P.get('lesion', {})
    les_txt = (f"r={les['corr']:.3f} (partial, controlling the shared FDE term, "
               f"{les.get('partial_corr', float('nan')):.2f}); Bland–Altman bias "
               f"{les['ba_mean_diff']:+.3f}&plusmn;{les['ba_sd_diff']:.3f}"
               if les else "(run the driver's lesion step)")
    fig_block = data_uri('fig_phase1_block_coupling_loo.png')
    fig_dim = data_uri('fig_phase1_dimensionality.png')
    fig_ws = data_uri('fig_phase1_weak_strong_cd.png')
    fig_les = data_uri('fig_phase1_lesion_validation.png')
    return f'''{BEGIN}
  <section>
    <div class="sechead"><h2>Analysis hardening before the recurrence sweep</h2><span class="tag">Phase 1</span></div>
    <div class="callout">Adversarial audit caught a <b>self-prediction confound</b> in the headline block-coupling
      test: the subpopulation coupling PCs included the target unit itself, inflating the within-class diagonal.
      Excluding the target (leave-one-out) <b>collapses</b> the apparent 5&times; double dissociation &mdash; the CI
      &ldquo;backbone&rdquo; arm vanishes ({bl['diag_ratio_ci']:.2f}&times;) and only a weak CD &ldquo;periphery&rdquo;
      arm survives ({bl['diag_ratio_cd']:.2f}&times;). At this single dense (L1=0) recurrence level the architecture
      is NOT yet cleanly present; the sweep is what should reveal whether it emerges with recurrence.</div>
    <div class="two">
      <figure><img alt="Block coupling: raw self-inclusive vs leave-target-out corrected"
        src="{fig_block}"><figcaption>&sect;1.1 <b>Block coupling, raw vs leakage-corrected.</b> The raw
        self-inclusive PCA gives CI {b['diag_ratio_ci']:.1f}&times; / CD {b['diag_ratio_cd']:.1f}&times;; the
        leave-target-out control gives CI <b>{bl['diag_ratio_ci']:.2f}&times;</b> / CD <b>{bl['diag_ratio_cd']:.2f}&times;</b>.
        Directional evidence only; magnitudes also inflated vs data.</figcaption></figure>
      <figure><img alt="Weak-form vs strong-form CD"
        src="{fig_ws}"><figcaption>&sect;1.3 <b>Weak- vs strong-form CD.</b> Per-context GLM fits separate
        &ldquo;silent in one context&rdquo; from remapping. All {ws.get('n_cd','?')} CD units are
        visual-preferring (the modality asymmetry Phase&nbsp;2 fixes): <b>{ws.get('n_weak_cd','?')} weak-form</b>
        + <b>{ws.get('n_strong_cd','?')} candidate-remapping</b> (an estimator-marginal n=1).</figcaption></figure>
    </div>
    <div class="two">
      <figure><img alt="Hidden-activity dimensionality, recurrent vs feedforward"
        src="{fig_dim}"><figcaption>&sect;1.4 <b>Manifold dimensionality.</b> On the smoothed signal, recurrent
        <b>PR {dr['participation_ratio']:.1f} / k90 {dr['k90']}</b> vs feedforward
        <b>PR {df['participation_ratio']:.1f} / k90 {df['k90']}</b>{resp_txt} &mdash; recurrent lower-D, as Kong
        predict. Caveat: near-tie on raw deconv; single seed.</figcaption></figure>
      <figure><img alt="Nested coupling gain vs canonical lesion"
        src="{fig_les}"><figcaption>&sect;1.2 <b>Nested gain vs canonical lesion.</b> The fast 2-fit nested
        coupling gain tracks the canonical per-group <span style="font-family:var(--mono)">network_pc</span>
        lesion: {les_txt}. The cheap gain is a valid proxy for the sweep.</figcaption></figure>
    </div>
  </section>
{END}
'''


def main():
    with open(HTML, 'r') as f:
        html = f.read()
    with open(os.path.join(REPORT, 'phase1_results.pkl'), 'rb') as f:
        P = pickle.load(f)
    section = build_section(P)

    if BEGIN in html and END in html:
        pre = html[:html.index(BEGIN)]
        post = html[html.index(END) + len(END):]
        html = pre + section + post
    else:
        anchor = '  <div class="methods">'
        html = html.replace(anchor, section + '\n' + anchor, 1)

    with open(HTML, 'w') as f:
        f.write(html)
    print(f'  ✓ Phase 1 section injected into {HTML}')


if __name__ == '__main__':
    main()
