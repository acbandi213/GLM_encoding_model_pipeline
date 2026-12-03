# Sandbox draft — one generalization index for mouse and monkey, shared TI / TD cuts

Script: [`master_index.py`](master_index.py) · figure: [`master_index_draft.svg`](../../../figures/sandbox/master_index/master_index_draft.svg) · tables: [`results/`](results/)

![draft](../../../figures/sandbox/master_index/master_index_draft.png)

## Question

Figure 4 e, k cut TI / TD inside each species, so both are 20 % TD and 20 % TI by construction. On one scale with one
pair of cuts, how does the TI / TD mix differ between mouse PPC and monkey FEF?

## Panels

a pooled index (species weighted equally) coloured by the shared TD / Int / TI cuts · b the same index by species · c % TD and
% TI per session · d cumulative distributions · e mouse − monkey difference under each control · f % TI vs across-task decoding.

## Method

- **Index.** The paper's cross-task generalization index (`snCCGP`, all trials), read from the cached Figure 4 label table
  (`analysis/sandbox/cache/066f0f72/labels.csv`; window `pre_2_1`, full setting). 8,187 mouse choice neurons (39 sessions,
  7 mice) and 1,123 monkey direction neurons (26 sessions, 2 monkeys).
- **Shared cuts.** 20th / 80th percentile of the pooled index with each species weighted equally (otherwise the mouse,
  88 % of the neurons, sets the cuts).
- **Per session.** % TD and % TI among a session's choice neurons, sessions with at least 10 neurons.
- **Tuning matched.** Mouse neurons reweighted so their best-task within-task accuracy has the monkey distribution.
- **Noise corrected.** Each index shrunk toward its session mean by the index reliability (split-half r, Spearman-Brown:
  0.74 mouse, 0.80 monkey).
- **Intervals.** 1,000 session bootstraps within species, cuts recomputed in each.
- **Panel f** ([`matched.py`](matched.py)). The Figure 4 f, g design with shared cuts: index from one trial half, % TI counted on
  half of a session's neurons, across-task accuracy decoded from the other neurons on the other trial half (10 trial splits x
  10 neuron splits, both directions). Sessions with at least 20 choice neurons: 36 mouse, 19 monkey.

## Result

| index version | TD cut | TI cut | % TD mouse / monkey | mouse − monkey, 95 % | % TI mouse / monkey | mouse − monkey, 95 % |
|---|---|---|---|---|---|---|
| all neurons | 0.456 | 0.623 | 17.9 / 22.1 | [−7.6, −1.0] | 25.5 / 14.5 | [+7.4, +16.4] |
| tuning matched | 0.457 | 0.618 | 17.4 / 22.6 | [−8.6, −1.7] | 25.2 / 14.9 | [+5.8, +15.7] |
| noise corrected | 0.474 | 0.605 | 15.2 / 24.8 | [−13.6, −5.9] | 26.1 / 13.9 | [+7.8, +17.2] |

- **The species differ mainly in the TI tail.** The mouse has 10–12 points more TI neurons in every version of the index.
- **The TD difference is small and not secure.** Monkey has 4–5 points more TD neurons; over sessions p = 0.076
  (Mann-Whitney), and with animal as a random intercept +3.1 points [−3.6, +9.7], p = 0.37.
- **The TI difference holds with animal as a random intercept.** Monkey − mouse −11.4 points [−21.5, −1.4], p = 0.026. Only two monkeys, so the animal-level estimate is weak.
- **Animals vary.** Monkey S 15.7 % TI (15 sessions), monkey Y 7.4 % (6 sessions); mice range from 12.5 % to 33.2 %.
- **Panel f: more TI neurons, better transfer, in both species.** Slope per +10 % TI: mouse +0.068 (r = 0.65, p < 0.001, 36
  sessions), monkey +0.098 (r = 0.65, p = 0.003, 19 sessions). The slopes do not differ (interaction p = 0.33), but at equal
  % TI the monkey sessions decode 0.075 lower (p = 0.017): composition under shared cuts does not account for the whole gap.

## What this draft does not yet show

- **Null-referenced TI / TD classes** (across-task accuracy against each neuron's own within-task ceiling) are not done.
- **Trial matching was tried and set aside** (`matched.py`, `results/matched_neurons.csv`): at 19 trials per task x choice cell the
  TI gap widens to 18 points, but the monkey index piles up near 0.5, so it is not in the figure.
- **Panel f uses half-trial indices that are not trial matched**, as in Figure 4 f, g.
- **Species colours** (purple mouse, orange monkey) are placeholders chosen to stay clear of the TI / TD colours.
- Panels are on one draft page at the Figure 4 e size, not yet split into per-panel SVGs with a layout file.
