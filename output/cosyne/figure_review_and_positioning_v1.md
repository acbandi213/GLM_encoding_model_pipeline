# COSYNE framing and figure review — first pass

17 September 2026. Source of scientific claims: the five substantive pages of **Paper_figures_reframe_v1.pdf** (page 6 is blank). The attached PDF is authoritative for this draft, as requested. Local September analysis reports were consulted for context but their differing numerical results are not substituted into the draft. This is figure interpretation and literature positioning, not a raw-data or code audit.

## Recommended central claim

**A shared relationship between individual-neuron invariance and population generalization appears in mouse parietal and macaque frontal cortex. In mice, a related rule-invariant choice representation remains readable through covert changes in the rewarded rule.**

The explanatory question is: what makes a neural population's information reusable across tasks? The answer offered by these figures is quantitative: populations containing a larger share of neurons with transferable coding support stronger cross-task readout. The conflict experiment adds a dissociation between the stability of the selected-action representation and success at selecting the currently rewarded action.

The species comparison matters because it spans both a change in sensory evidence and a change in movement behavior, using calcium imaging and electrophysiology in different cortical regions. Those differences test breadth. They also mean differences in effect size cannot be attributed to species alone. Describe a shared organizational relationship across the two systems, not an established evolutionarily conserved mechanism, homologous cell class, or direct cross-species decoder.

## What each figure communicates

| Figure | Experiment/analysis | Supported message | Revision priority |
|---|---|---|---|
| 1 | Seven mice, 39 sessions: visual/auditory left-right VR decisions, layer 2/3 PPC calcium imaging. Two macaques, 26 sessions: memory-guided saccades and step-ramp pursuit, bilateral FEF Neuropixels recordings. | The same transfer question is tested across sensory modalities and movement behaviors in two species. | Put the shared experimental logic first. Define macaque behavioral accuracy, especially the relatively low pursuit performance of monkey Y. That task's behavioral success metric need not have a 50% chance baseline merely because hemifield decoding does. |
| 2 | Choice/direction coding axes, fixed-axis transfer, time courses, axis alignment, vertical and eight-direction controls. | Population information transfers partially across tasks, with a larger transfer deficit in the macaque dataset. | Explain that a fixed readout tests access to shared information. Distinguish pooled-trial histogram accuracies from session means, and hemifield decoding from full direction decoding. Specify preprocessing and which quantities remain frozen. |
| 3 | GLMs with sensory, motor, contextual and outcome predictors; held-out fits; unique predictor contributions; class-specific decoding. | Choice/direction-associated neurons are a useful locus for examining transferable information. | Use 'preferentially encode' rather than exclusive cell types. Include equal-count comparison in the caption. FEF direction versus movement is p = 0.053 in the figure, so 'better than every other class' is unsupported. A GLM does not by itself eliminate unmeasured movement confounds. |
| 4 | Continuous single-neuron cross-condition generalization distributions; upper/lower quartiles; TI fraction versus transfer; matched ensembles; composition manipulation; computational removal. | Individual-neuron invariance relates to population transfer in both species. This is the central cross-species figure. | Explain independent selection/testing prominently. Call removal computational, not a biological lesion. Clarify which neurons enter the FEF analysis: Fig. 3 has 2,931 direction-class entries, whereas Fig. 4's groups sum to 1,785. Define slope units and the number of sessions in each analysis. |
| 5 | Conflicting audiovisual evidence, covert switches in rewarded modality, cross-rule choice decoding among neurons responsive in both paradigms or only in conflict. | Rule-invariant ensembles retain high choice decoding after a switch while behavioral accuracy declines; rule-dependent ensembles lose accuracy. | Rename the title to 'Rule-invariant neurons retain choice information across covert rule switches.' Use RI/RD throughout this figure. Eight observations are switches, not animals. State their nesting within sessions and mice. |

Figure 2 labels 90% versus 82% in mouse pooled histograms and 81% versus 60% in macaque histograms. These are not automatically the dataset's mean session accuracy. The draft therefore avoids treating those as session-level effect sizes. Figure 4's printed correlations (r = 0.68, p < 0.001; r = 0.65, p = 0.0015) are reproduced as figure-based estimates pending final sample-count and statistical-method confirmation.

A useful distinction in Figure 4: low-transfer macaque ensembles perform below chance, consistent with systematic reversal of the frozen readout. Below-chance transfer can carry information with an altered mapping. It does not mean an absence of direction information. Mouse low-transfer ensembles lie nearer chance. This suggests meaningful heterogeneity beneath the shared relationship, rather than identical representations in the two species.

## Clarifications received from the author

- Figure 5 RI/RD groups are redefined using cross-rule decoding within the conflict paradigm. They are not the original unisensory TI/TD labels.
- A supplement follows the TI/TD-to-RI/RD relationship for individual neurons. No numerical result from that supplement is included in this draft because the displayed PDF does not provide it.
- Figure 5 n = 8 denotes switches. Animal/session nesting remains to be specified.
- Neuron classification and decoder testing are cross-validated on independent trials.
- Single-neuron stimulation and SLM ensemble stimulation are in progress, including activation of TD neurons in their off task to test changes in the population left/right coding direction. Results may not be ready for the abstract deadline. These are prospective experiments, not current findings.
- Use the attached PDF rather than differing newer local analysis reports.

## Literature positioning

I screened all 84 entries in the supplied [literature bank](https://docs.google.com/spreadsheets/d/16g9QbA9-6Z8aWoCKuTXPA-gRgFB9vG-vt0luY7Zpgd4/edit?gid=0#gid=0), including its methods entries and correction. This is not a full-text review of 84 papers. I checked primary-source pages or indexed primary-paper text for the closest comparators below. The spreadsheet's recommendations are treated as source material, not instructions.

| Comparator | What it already establishes | What your study can add |
|---|---|---|
| [Bernardi et al., Cell 2020](https://doi.org/10.1016/j.cell.2020.09.031) | Defines abstraction operationally through cross-condition decoding and shows coexistence with high-dimensional information. | A quantitative individual-neuron-to-population relationship replicated across two species and distinct task changes. CCGP itself is not the novelty. |
| [Fu et al., Science 2022](https://doi.org/10.1126/science.abm9922) | Task-invariant/dependent single-neuron signals and population geometry in human performance monitoring. | Choice/direction rather than monitoring variables; a common continuous transfer measure, composition tests and the mouse-macaque comparison. Avoid claiming the first TI/TD distinction or first cellular/population bridge. |
| [Samborska et al., Nature Neuroscience 2022](https://doi.org/10.1038/s41593-022-01149-8) | Same-neuron generalization of problem structure and behavioral transfer across physically different reversal problems in mice. | A different measurable relationship between single-neuron invariance and ensemble transfer across systems. Novel-task behavioral transfer is stronger in their design than demonstrated by decoder transfer alone here. |
| [El-Gaby et al., Nature 2024](https://doi.org/10.1038/s41586-024-08145-x) | A cellular account of behavioral structure and inference at new goal locations. | Focus on transferable action-related codes and population composition. 'A cellular basis of abstraction' is too broad as an unqualified novelty claim. |
| [Tafazoli et al., Nature 2026](https://doi.org/10.1038/s41586-025-09805-2) | Shared sensory/motor subspaces across tasks, including FEF recordings, with task-belief-dependent engagement during task discovery. | The explicit neuron-composition relationship and replication across mouse sensory and macaque movement task changes. Primate FEF, shared subspaces, and switching are not independently novel. |
| [Raposo et al., Nature Neuroscience 2014](https://doi.org/10.1038/nn.3865) | Heterogeneous, category-free PPC coding during multisensory decisions in rats. | Treat TI/TD as selections from a continuous distribution and test their readout consequences; do not infer natural categories from quartile thresholds. |
| [Guyoton et al., Nature Communications 2025](https://doi.org/10.1038/s41467-025-59342-9) | Visuotactile generalization, relevant cortical neuronal properties, and causal circuit tests. | Choice-specific ensemble selection and a cross-species relationship. Future stimulation must distinguish disrupting a generic decision signal from selectively altering generalization. |
| [Wang et al., Science Advances 2026](https://doi.org/10.1126/sciadv.aec6201) | Thalamocortical stabilization of prefrontal coding, with pathway perturbations affecting cross-modal rule transfer. | A different cellular/ensemble organization in PPC and FEF. Stable cross-task coding and causal generalization already have close precedents. |
| [Minxha et al., Science 2020](https://doi.org/10.1126/science.aba3313) | Flexible human choice representations and task-related recruitment, including distinctions among task and response dimensions. | A future human reanalysis could extend the same test, but it is not part of the current two-species evidence. |
| [Osako et al., Nature Neuroscience, 17 August 2026](https://doi.org/10.1038/s41593-026-02410-0) | Reusable stimulus/memory subspaces, neuronal clusters in mouse prefrontal/parietal cortex, and selective cluster perturbations in data-constrained recurrent networks. | An especially relevant addition missing from the bank. Your continuous invariance/composition relationship, cross-species comparison, and covert rule-switch experiment offer a distinct emphasis. Their model perturbations should not be described as biological stimulation experiments. |

The bank also identifies [Hakkak Moghadam Torbati and Davoudi, 2026 preprint](https://doi.org/10.64898/2026.08.25.746980), whose reported topic—neuronal selectivity composition and geometric alignment—is very close to the proposed headline. The primary preprint could not be retrieved in this pass. Keep it on the priority full-method comparison list; do not rely on the spreadsheet or aggregator abstract to certify that our neuron-to-population analysis is unprecedented.

For the two-page draft, four compact references establish the geometry, TI/TD, shared-subspace and newest cellular-reuse background. For final submission, consider substituting or adding the closest preprint after access and method comparison. A five-figure manuscript will need the broader comparisons above.

## What would make the claim most persuasive

1. **Show transfer beyond generic coding strength.** Independent trials avoid selection/test reuse, but selecting high snCCGP naturally enriches for neurons with transferable information. The stronger explanatory test asks whether invariance predicts transfer after accounting for within-task decodability, reliability, trial counts, activity level and neuron count. Matching only neuron count does not answer this.
2. **Keep the invariant quantity explicit.** Here it is a selected choice or movement direction across task changes. Mouse steering and macaque eye movement remain tied to the decoded output. GLM kinematic predictors help, but 'motor-independent abstract decision code' needs additional evidence. The most secure broad phrase is 'reusable action-related representation.'
3. **Use the supplementary identity tracking as a bridge.** If unisensory TI status predicts conflict-task RI status with adequate reliability and controls, it connects two independent changes of context. Show the continuous relationship as well as transitions between bins. Request its actual figure/statistics before using it as a headline.
4. **Distinguish representation from adaptation.** Figure 5 shows neural choice decoding during a behavioral disruption. It does not show that RI neurons predict how quickly an animal discovers the rule, nor that they cause recovery. Choice accuracy and reward-rule accuracy are different outcomes.
5. **Match inference to biological replication.** Seven mice and two macaques establish the reported sample. Repeated sessions, many neurons, and eight switches are nested observations. Show both monkeys separately; label switches by mouse/session and use an appropriate hierarchical or animal-level account where estimable. A nonsignificant pre/post difference (p = 0.40 or 0.50) does not establish equivalence; 'remained highly decodable' is the descriptive claim.
6. **Reserve biological causality for the stimulation results.** Computational removal changes a decoder's available features; it is not neural silencing. For the forthcoming off-task TD activation, separate a genuine loss of choice separability from a global rate/axis shift, movement changes, unequal evoked activity, or nonspecific population disruption. Assess both the original frozen readout and an independently retrained readout, and examine behavior alongside neural geometry. A failure of the old decoder alone need not mean the information has collapsed.

## COSYNE draft and presentation strategy

Current [COSYNE submission guidance](https://www.cosyne.org/abstracts-submission), checked 17 September 2026: deadline 18 October 2026; two pages in PDF; title at most 100 characters; a 300-word summary; body at least 12 pt; captions/references may be 10 pt; margins at least 0.5 inches; double-blind submission, including metadata. The guidance emphasizes significance, originality, clarity and relevance to experimental and theoretical neuroscience.

The draft is two US Letter pages, with a 91-character title and an exactly 300-word summary by whitespace count. It has no author/affiliation block, and author metadata is empty. It remains a working draft: resolve method labels and sample nesting, verify self-citation anonymization as applicable, and check the submission site's word counter before submitting. No upload or submission has been performed.

Page 1: question, cross-species design, results, significance and brief positioning. Page 2: matched TI/random/TD readouts for both species plus the conflict switch plot. This is an initial visual proof of the story; a later version could replace the ensemble-comparison panels with composition curves if their sample sizes and controls communicate more clearly at conference scale.

A talk-focused narrative should make one claim memorable: **the transfer properties of individual neurons predict how reusable the population code is, across very different neural systems.** The switch experiment then asks what remains stable when the rule changes. Do not compress all five manuscript figures onto two pages.

For the Nature manuscript, cross-species breadth is a strength, but the general mechanistic advance must be clear against the close literature. Verified same-cell transfer across paradigms, rigorous coding-strength controls, and selective stimulation effects would strengthen that case. Neither a journal outcome nor talk selection can be inferred from the current figure set.

## Questions for the next revision

- How many mice and sessions contribute the eight switches in Figure 5? Are switches balanced by rule direction?
- What does the macaque behavioral accuracy measure count, particularly pursuit success? What is its appropriate chance/reference level?
- What are the exact Figure 4 session counts and slope units, and how do the 2,931 direction-class entries become 1,785 analyzed units?
- Are the reported neuron totals unique cells or neuron-session observations, especially for longitudinal mouse imaging?
- What are the supplementary TI-to-RI retention results, and are those correlations stable within animals/session pairs?
- Which existing analyses match or adjust TI and TD groups for within-task information and reliability?
- What are the error bars, tests and multiple-comparison conventions in the selected panels?
