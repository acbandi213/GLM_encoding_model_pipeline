# Manuscript review and suggestions for a Nature submission

**Manuscript:** A neuronal continuum for sharing choices across tasks  
**Review date:** 22 October 2026  
**Target journal:** Nature  
**Constraints:** Preserve the current main and extended-data figure order. Keep the conflict-task data and analyses in the supplement because of the low sample size; treat them as supporting evidence rather than a central pillar of the Nature submission. Further analyses are options for consideration, not commitments.

This review consolidates the manuscript feedback and adapts the recommendations to the authors' stated Nature target and fixed figure order. It assesses the supplied manuscript, methods, legends, and all pages of both figure PDFs. It is not a code audit or data reanalysis. Supplementary Tables 1–3 were referenced but were not supplied. Bracketed author notes in the documents were treated as unresolved editorial material, not instructions to perform work.

## Overall assessment

The writing is already strong, the empirical foundation is substantial, and the connection between individual neurons and population transfer is potentially compelling. Nature is an ambitious target. The main challenge is establishing why the observed organization represents a substantial conceptual advance beyond mixed selectivity, shared subspaces, and heterogeneous mixtures of shared and task-specific signals.

The strongest contribution is that partial population transfer conceals reproducible differences among identifiable neurons, demonstrated across mouse parietal and macaque frontal recordings and examined systematically in multitask networks. The small conflict-task dataset provides supplementary evidence that these differences can retain predictive value beyond the original task comparison. The central argument should stand on the two primary preparations and network results without depending on that extension. The key question for a Nature submission is what explanatory insight that breadth establishes.

The manuscript is strongest when it argues that the composition of a neural population matters for which information can be read out across tasks. Its evidence is less direct for behavioral generalization, protection from interference, or a circuit mechanism that downstream regions actually use.

The fixed figure order can support this argument. The revision should make each figure's role explicit in the prose and strengthen the interpretation of the existing sequence rather than reorganizing it.

## Impact and novelty

### What is most persuasive

- TI/TD labels predict decoding on separate trials, addressing an important source of circularity.
- The qualitative organization appears in two substantially different experimental preparations.
- The small conflict-task dataset provides supporting evidence that neurons identified in the unisensory tasks retain predictive value in another task setting; its limited sample size constrains the strength of that inference.
- Networks permit systematic comparisons across task relationships that are not available in the biological experiments.
- The macaque population contains both a subset with substantially better transfer and a subset that predicts the opposite response across tasks. This makes the functional consequences of heterogeneous tuning concrete.

The likely impact is strongest for systems and computational neuroscience. The broader significance would increase if an additional analysis connected the continuum to a specific explanation of task dependence that existing population summaries do not provide.

### What should not carry the novelty claim alone

Shared representations, coexistence of shared and task-specific signals, and abstraction emerging from multitask learning have strong precedents. A continuous distribution of neuronal properties is also plausible under generic mixed representations. The novelty claim should therefore emphasize the reproducibility, predictive value, and interpretation of individual neurons' positions along the distribution.

Relevant comparisons include:

- [Tafazoli et al., Building compositional tasks with shared neural subspaces](https://www.nature.com/articles/s41586-025-09805-2): compositional reuse of sensory and motor representations.
- [El-Gaby et al., A cellular basis for mapping behavioural structure](https://www.nature.com/articles/s41586-024-08145-x): a cellular implementation of transferable behavioral structure.
- [Johnston and Fusi, Abstract representations emerge naturally in neural networks trained to perform multiple tasks](https://www.nature.com/articles/s41467-023-36583-0): abstraction emerging from multitask learning.
- [Driscoll et al., Flexible multitask computation in recurrent networks utilizes shared dynamical motifs](https://www.nature.com/articles/s41593-024-01668-6): reuse of computational motifs across tasks.

These studies are already cited in the manuscript. The opportunity is to sharpen the distinction from their conclusions, not simply add more citations.

## Framing the research question

Foreground whether shared choice information is carried by reproducibly identifiable neurons and how their contributions explain population transfer across the two primary preparations. Whether those neuronal properties extend to another task setting is a secondary question supported by the small conflict-task dataset.

Keep the conflict-task data and analyses in the supplement, currently Extended Data Fig. 7, because of the low sample size. A brief, qualified main-text reference can explain the supporting observation without making it a headline result or a necessary premise of the central claim. Do not promote this dataset into a main figure or make stronger third-task validation essential to the Nature framing.

Keep three levels of claim distinct:

| Level | Evidence and appropriate interpretation |
| --- | --- |
| Cross-task readout generalization | Directly tested by training a decoder in one task and evaluating it in another, with the preprocessing qualifications below. |
| Reusable neuronal response representation | Supported across the primary task pairs by reliable neuronal differences, subject to controls for signal strength and selection. Extension to the conflict setting is supplementary evidence with limited sampling. |
| Behavioral transfer, interference protection, and downstream circuit use | Motivations and possible implications; not directly established by the current biological experiments. |

In the small conflict-task dataset, the readout follows the response when the rule changes and behavior is incorrect. This is consistent with a reusable response signal, but the low sample size limits generalization beyond the sampled animals and sessions. It does not show that the same neurons enable successful rule adaptation. The supplementary presentation should state the animal and session counts clearly and avoid treating a nonsignificant pre/post difference as proof of unchanged performance.

Similarly, XOR decoding establishes accessible task-by-choice interaction information. It does not establish that TD neurons prevent interference. The reported losses after TD removal, 1.4 percentage points in mice and 4.1 in macaques, should be interpreted as contributions rather than evidence that these neurons uniquely carry all task-specific information.

## Further analyses to consider

The following priorities reflect their potential to resolve consequential reviewer objections. They do not require changing figure order; suitable results could be incorporated into existing figure groups, extended data, or supplementary material.

| Priority | Analysis | Main question resolved |
| --- | --- | --- |
| 1: interpretation control | Freeze preprocessing from source-task training data | Does transfer survive when the complete mapping from raw activity to predictions remains unchanged? |
| 1: central novelty control | Match within-task decoding strength and reliability | Does the index distinguish cross-task consistency beyond stable signal-strength differences? |
| 1: explanatory opportunity | Separate forward- and backward-step pursuit trials | Can the macaque TD reversal be explained by a specific stimulus-to-response relationship? |
| 2: stronger conceptual test | Compare with matched latent-mixture or geometry-preserving surrogates | What does the neuronal organization reveal beyond generic mixing of shared and task-specific signals? |
| 2: robustness | Animal-aware summaries, balanced accuracy, and block-aware validation | Are the effects robust to sampling hierarchy, choice imbalance, and temporal structure? |
| 3: optional model extension | Controlled task-mapping or architecture manipulation; matched silencing controls | Which modeling assumptions produce the effect, and what mechanism do the network results identify? |

### 1. Frozen-preprocessing transfer

The Methods describe z-scoring separately within each task and, for Fig. 2, recentering using each task's own mean. The classifier weights can therefore remain fixed while the transformation from raw activity to classifier inputs changes between tasks.

This is a legitimate way to ask whether coding is shared after removing baseline and gain differences. It is a narrower claim than an unchanged biological readout operating on raw activity.

Suggested comparison:

- Estimate normalization and classifier parameters from source-task training trials only.
- Apply the entire transformation unchanged to the target task.
- Compare this with the current task-specific normalization procedure.
- Ensure preprocessing is estimated within training folds for within-task validation.

If the core effect survives, the fixed-readout interpretation becomes stronger. If it depends on target-task normalization, report that dependency and frame the result accordingly. This concern does not establish that the existing results are invalid.

Also explain why the single-neuron index uses unnormalized activity while the population readouts normalize within task. Baseline shifts can affect the two measures differently.

### 2. Separate task consistency from signal strength

A neuron can preserve its preference across tasks but decode poorly because it is noisy. Another can receive a higher cross-task index because it carries stronger signals, even if it is not proportionally more invariant.

Separate-trial labeling addresses reuse of estimation noise, but does not eliminate stable signal-to-noise differences. This matters because TI abundance also predicts within-task accuracy and mouse TD neurons decode less well even within tasks.

Suggested analyses:

- Compare subsets matched on within-task decoding strength in both tasks and, where feasible, reliability.
- Display within-task strength alongside cross-task preference agreement or signed selectivity.
- Evaluate a continuous relationship in addition to top/bottom quintile comparisons.
- Assess sensitivity to tail thresholds in the biological datasets, rather than relying only on network robustness.

If matching greatly reduces the differences, the index may still be a useful predictor of transferable information, but its interpretation as task independence should be narrowed.

### 3. Test the pursuit-step explanation

The Discussion proposes that backward-step pursuit reverses the relationship between initial target location and movement direction. Some apparent TD choice neurons may therefore preserve a sensory preference.

This possibility is consequential because the macaque direction predictor group includes target-locked directional information and the analyses use correct trials. Including kinematics in the GLM does not by itself isolate an abstract choice variable.

Monkey S has forward- and backward-step trials. A focused analysis could:

- Measure tuning and cross-task transfer separately for the two step conditions, with direction and trial counts controlled where feasible.
- Test within the same neurons whether reversal depends on step direction.
- Distinguish target-position-related from movement-direction-related contributions within the broader direction group.
- Report both transfer directions rather than only their average when this helps interpretation.

A positive result could explain an otherwise puzzling biological difference and provide a concrete link to the network task-mapping account. A negative result would constrain that account. The test is limited to the animal and sessions containing both step conditions.

This is probably the highest-value additional biological analysis suggested by the supplied manuscript.

### 4. Test a stronger alternative to specialized neuronal organization

The introduction contrasts heterogeneous neuronal roles with an account in which neurons share a similar fraction of the common code. Stable subset differences can also emerge from generic mixtures of shared and task-specific latent signals, especially when signal strength varies.

A stronger comparison would ask whether a surrogate with relevant population geometry, signal strength, and noise reproduces the observed index distribution, subset effects, and cross-task stability. Geometry-preserving rotations or a fitted latent-mixture model could be candidates, but the preserved quantities and biological limitations must be specified before interpreting the result.

The purpose is not to require discrete neuronal classes. It is to determine what additional structure is revealed by the identities of the recorded neurons. If a simple surrogate reproduces the principal effects, that would narrow the mechanistic claim without eliminating the empirical observation.

### 5. Strengthen robustness and uncertainty estimates

- Show the principal TI/TD effects separately in each animal.
- Use animal-aware uncertainty estimates where feasible; session-level averaging alone does not remove nesting within animals.
- Test whether session-composition relationships persist within each monkey, rather than reflecting between-monkey differences.
- Check balanced accuracy or suitable label-shuffle baselines when choice proportions differ.
- Consider block-aware or temporally separated validation to assess sensitivity to drift and block structure.
- Distinguish planned primary comparisons from exploratory families of tests; the Methods currently state that no multiple-comparison correction was applied.

With two macaques, transparent replication in each animal is more informative than pooled session significance alone. These recommendations do not imply that a new animal is automatically required.

### 6. Clarify what the networks explain

The networks share an output ring across tasks and receive explicit task identity. These choices make shared response representations useful, even though the exact TI/TD distribution is not explicitly imposed.

Qualify the statement that the organization emerges without being built into the networks. The continuum is emergent within an architecture and training regime that encourage response sharing.

Potential extensions include a controlled change to task mapping with other features held constant, comparison with a simpler latent-mixture model, or a test of dependence on shared output structure. For silencing, matching control units on activity and output influence would help distinguish a special shared role from greater general importance to network output.

The noise level is selected to match recorded decoding results. Describe this as a fitted correspondence, not an independent quantitative prediction. The failure to reproduce the macaque below-chance TD readout remains informative and should stay explicit.

## Writing revisions

The concrete mouse and monkey examples work well, and the introduction's contrast between population transfer and its single-neuron organization is the intellectual center of the paper. The Discussion acknowledges important limitations clearly.

Recommended revisions:

- Shorten the introductory literature inventory and reach the research question earlier.
- Replace “studies disagree” with language recognizing that different tasks, areas, and measures may expose different regimes.
- Reduce repeated uses of “carry,” “share,” and “keep the tasks apart” when a specific quantity—preference, decoder accuracy, or task interaction—would be more informative.
- Keep TI/TD explicitly operational: relative tails of a distribution, with different thresholds across species, not cell types or proof of complete task independence.
- Describe the observed broad distribution and lack of evident separation without treating a unimodal histogram as proof that latent classes are absent.
- Distinguish response-side or movement-direction signals from an abstract decision variable, especially in the macaque preparation.
- Correct “before movement” where the analysis uses a ±50 ms window around movement onset. The mouse index also includes post-turn activity, so its interpretation is not purely prospective.
- Qualify the transfer–axis-alignment explanation: accuracy also depends on signal magnitude, noise, offsets, and sampling.
- Because mouse fields were not matched across sessions, describe 60,495 as neuronal observations across sessions, potentially including repeated cells, rather than implying confirmed unique neurons.
- Avoid implying that the cross-species comparison isolates the effects of task relation: species, cortical area, recording method, and task switch differ together.

The title is accessible, but “sharing choices” is slightly imprecise and “continuum” foregrounds the feature most vulnerable to being judged expected. An optional direction is to emphasize neuronal organization of shared choice representations. Avoid “conserved mechanism” without stronger mechanistic evidence.

## Strengthening the narrative with figure order fixed

Retain Figures 1–5 and Extended Data Figures 1–8 in their existing order. The conflict-task data and analyses remain supplementary because of low N.

- **Fig. 1:** State precisely what is shared across each task pair and what the two preparations jointly test. Present the comparison as replication across different settings, not a controlled species comparison.
- **Fig. 2:** Establish the population phenomenon and make the normalization qualification visible. Avoid suggesting that accuracy alone determines geometric alignment.
- **Fig. 3:** Explain why identifying choice-related neurons is necessary for the next inference. Keep the main-text description concise while preserving the encoding-model controls.
- **Fig. 4:** Make reliable neuronal heterogeneity and its contribution to transfer the central claim. Explicitly distinguish separate-trial validation from controls for stable signal-strength differences.
- **Extended Data Fig. 7:** Keep the conflict-task data and analyses supplementary, with a brief and appropriately qualified main-text reference. Present them as supporting evidence for extension to another task setting, explicitly acknowledge low N, and avoid claims of successful rule adaptation or broad third-task validation. The central argument should not depend on this dataset.
- **Fig. 5:** State what the network analysis adds beyond reproducing the biological analysis: a systematic relationship between task mappings and representational organization, within the tested model.

The repeated species layout and consistent colors support comparison. Fig. 4 and Extended Data Fig. 8 are dense; simplify redundant annotations or schematics and check label readability at intended publication size. This does not require changing figure order.

## Reporting and submission-readiness issues

These observations refer to the supplied versions. Verify them against the authoritative analysis outputs before deciding which document should change.

| Location | Observation | Suggested action |
| --- | --- | --- |
| Fig. 4f–g | Plotted mouse slopes/correlations are approximately −0.123/−0.55 and +0.088/+0.66; the legend gives −0.137/−0.61 and +0.090/+0.69. | Reconcile figure, legend, text, and statistics table. |
| Extended Data Fig. 7e | The figure labels n = 8; the legend and Methods describe 7 eligible pairs for the relevant readouts. | Reconcile inclusion criteria and panel-specific sample sizes. |
| Extended Data Fig. 3g | The panel reports 29% and n = 37,331; the manuscript emphasizes 4,151/11,878 = 35% after quality control. | Make the populations and denominators explicit and consistent. |
| Extended Data Fig. 1a legend | The legend states that values below 55% are drawn at 55% and that bars and tests use the drawn values. | If accurate, recompute summaries and tests from original values. Display clipping should not change inferential data. If inaccurate, correct the legend. |
| Methods | Protocol, recording-count, training, software, and availability placeholders remain. | Resolve author notes and verify final counts and versions. |
| Supplementary Tables 1–3 | Referenced but absent from the reviewed package. | Include them in the submission package and cross-check statistics and design matrices. |

## Suggested revision sequence

1. Reconcile reporting discrepancies and settle the authoritative analysis versions.
2. Evaluate frozen-preprocessing transfer and signal-strength-matched comparisons.
3. Test the pursuit-step explanation if the existing data support an adequately powered comparison.
4. Decide whether a matched latent-mixture or geometry-preserving surrogate is needed to support the intended conceptual claim.
5. Add targeted robustness analyses and calibrate claims to their outcomes.
6. Revise the abstract, introduction, transitions, and Discussion for the Nature submission while retaining figure order and keeping the low-N conflict-task results as supplementary support rather than headline evidence.

The value of this revision will come from making the explanatory advance unmistakable and ruling out the most consequential alternatives. Additional analyses should answer those specific questions rather than simply expand the number of controls.

## Source documents

- [Main_text_v4.docx](</Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Nature/Main_text_v4.docx>)
- [Methods_v3.docx](</Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Nature/Methods_v3.docx>)
- [Figure_legends_v4.docx](</Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Nature/Figure_legends_v4.docx>)
- [Generalization_main_figures_v4.pdf](</Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Nature/Figures/Generalization_main_figures_v4.pdf>)
- [Generalization_supp_figures_v4.pdf](</Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Nature/Figures/Generalization_supp_figures_v4.pdf>)
