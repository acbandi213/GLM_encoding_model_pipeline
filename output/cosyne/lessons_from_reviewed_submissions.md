# Lessons for “A neuronal substrate for cross-task generalization”

Based on all ten supplied submissions and nine reviews. The review document contains no entry for “A cortical output channel for perceptual categorization.” Program matches were checked separately against the supplied COSYNE 2026 program; absence is not proof of rejection.

## Most useful writing models

**Flexible cortical interactions support adaptive inference in changing environments (review: 9/10).** The clearest conceptual model: a specific environmental manipulation motivates a prediction about how cortical computations change. Results form an interpretable trade-off rather than an inventory. Quantitative evidence and a sensory-encoding comparison support the argument. The review still raises substantial questions about mutual-information estimation and task confounds. A high score does not establish that those concerns were resolved.

**Dynamic routing through context-dependent attractor dynamics in frontal cortex (7/10).** A compact proposed mechanism links task context to selective sensory routing. Modeling has a defined explanatory role. The review questions whether task structure and architectural assumptions could produce the apparent mechanism. Borrow the explanation-first structure, while separating computational interventions from biological causality.

**Functional roles of linear and categorical coding neurons in gustatory cortex dynamics during perceptual decision-making (7/10).** Especially relevant chain from individual-neuron coding to population dynamics and model output. The review identifies inadequate explanation of neuronal classification, the comparator group, and missing biological data. Our submission must show an example neuron alongside the population effect and explain the continuous invariance measure and quartile selection.

**A cortical output channel for perceptual categorization (no supplied review).** Useful editorial example: short result-bearing headings, a task schematic, and controls adjacent to the inference they address. This is a writing judgment, not a known reviewer ranking or acceptance outcome.

## Lessons from the other reviews

- Zero- and few-shot rule inference (5/10): extensive data and causal experiments did not overcome an unclear task explanation. Define what changes, what remains shared, and what successful transfer means before describing analyses.
- State-dependent modulation of neocortical sensory processing (6/10): specify decoding epochs and what the decoded variable can be distinguished from.
- Distinct behavioral and sensory stimulus adaptation dynamics (6/10): explain metrics and the improvement over a meaningful comparator; avoid anatomical conclusions unsupported by recorded regions.
- Latent behavioral states modulate fronto-striatal neural dynamics (3/10): define coupling measures and distinguish proposed internal-state effects from behavior that differs between conditions. The review calls this circularity; the more general concern is whether the interpretation survives behavioral confounds.
- Structured orbitofrontal cortex tuning dynamics (6/10): similar response timing is insufficient evidence of shared computational content. Define and validate categories rather than presenting them as natural cell types.
- State-dependent cortical dynamics (4/10): information loss after computational feature removal is not equivalent to causal control of behavior. Perturbations may also change the states used to classify trials.

## Concrete changes to our next draft

1. Preserve the preferred title. Open with the link between single-neuron coding and reusable population readouts.
2. Introduce mice and macaques as tests of the same relationship across different task changes: sensory modality in mouse PPC, eye-movement behavior in macaque FEF. Species, area, task, and recording method differ together; do not interpret differences as isolated species effects.
3. Explain generalization operationally: train in one task, test in the other with the readout fixed. Distinguish choice from instructed movement direction.
4. Build the central result around continuous neuronal invariance, equal-count ensemble comparisons, and ensemble composition. The session correlations (r = 0.68 and 0.65 in the authoritative figure PDF) provide concise quantitative support.
5. Describe the high/low groups as selected portions of a continuum. State independent-trial classification and evaluation.
6. Present rule conflict as a further test of representational stability. RI/RD are redefined in that paradigm; n = 8 counts switches. Do not imply they are the original TI/TD neurons or eight independent animals.
7. Distinguish stable coding of selected action from correct selection of the rewarded action. Preserved decoding during errors does not by itself demonstrate successful behavioral generalization.
8. Reserve completed causal language for completed perturbation data. Computational removal concerns the decoder ensemble. Ongoing stimulation can strengthen a later revision if results are ready.
9. Use result-bearing paragraphs and integrate a compact task diagram, a single-neuron example, paired species results, and the conflict result. Give the main relationship more space than the GLM inventory.
10. Use the original five-figure PDF as numerical authority; do not import newer workspace statistics without approval. Maintain requested working format: Arial 11, black, single spacing, justified, 0.5-inch margins. Previously checked conference body-font requirements differ; resolve formatting for the submission version.

## Proposed narrative order

Question → two complementary experimental settings → partial transfer → single-neuron invariance predicts population transfer → composition tests → rule-conflict extension → bounded general implication.

The scientific contribution to emphasize is the experimentally observed link between neuronal invariance and population transfer across distinct sensorimotor systems. Avoid reducing it to the presence of task-invariant neurons, or presenting cross-species breadth alone as the discovery.
