# A neuronal substrate for cross-task generalization

Working draft, 17 September 2026. Anchored to the attached PDF, not newer local analysis variants.

## Summary (300 words)

Flexible behavior requires neural representations that preserve useful information across tasks while accommodating changing demands. Yet population-level generalization does not reveal how the transfer properties of individual neurons organize a reusable code. We tested this relationship across two species, cortical areas, and forms of task change: sensory modality in mice and eye-movement behavior in macaques.

We imaged posterior parietal cortex in seven mice performing visual and auditory decisions across 39 sessions, and recorded frontal eye field activity in two macaques performing memory-guided saccades and smooth pursuit across 26 sessions. Population readouts transferred choice or movement-direction information between tasks, but less accurately than within tasks. Generalized linear models identified neurons preferentially encoding choice or direction among neurons encoding sensory, kinematic, contextual, and outcome variables.

Within these choice- and direction-encoding populations, single-neuron cross-task generalization varied continuously. On independent trials, neurons in the upper quartile supported stronger population transfer than equally sized random or lower-quartile groups. Across sessions, the fraction of high-generalization neurons correlated with population transfer in both mice and macaques (r = 0.68 and 0.65, respectively). Manipulating the composition of decoder ensembles systematically altered transfer; computational removal of high-generalization neurons reduced it relative to matched random removal. Thus, a common relationship between neuronal invariance and population generalization appeared across distinct sensorimotor systems.

We examined mouse choices when conflicting audiovisual cues were governed by covertly switching reward rules. Readouts from neurons with high cross-rule generalization retained high choice-decoding accuracy after a switch, despite a decline in behavioral accuracy; readouts from low-generalization neurons deteriorated. This dissociation suggests that a stable representation of the selected action can persist while the mapping from sensory evidence to rewarded action changes.

Together, these findings identify a shared neuronal organization of partial cross-task generalization and suggest how reusable action-related information can coexist with task-dependent cortical activity across species.

## Additional detail

Cross-condition decoding provides an operational measure of representational generalization [1]. Prior studies establish task-general neuronal signals and shared subspaces [2-4]. Here, the central test is whether the distribution of individual-neuron transfer predicts population transfer across distinct cortical systems.

For mouse posterior parietal cortex, the task change replaces visual with auditory evidence for a left/right choice. For macaque frontal eye fields, it replaces memory-guided saccades with step-ramp pursuit. A population coding direction and decision threshold learned in one task are applied to the other. Transfer is partial in both datasets; the experiment does not require direct alignment between species.

Single-neuron cross-condition generalization performance (snCCGP) ranks choice/direction neurons. The upper and lower quartiles define operational task-invariant (TI) and task-dependent (TD) groups. Neuron classification and decoder testing use independent trials. Equal-count ensemble comparisons link these ranks to population transfer. These groups sample a continuous distribution, rather than establish discrete cell types.

## Figure selection

A-B: source Fig. 4e,f, equal-count TI/random/TD ensembles in mice and macaques. C: source Fig. 5e, cross-rule decoding and behavioral accuracy.

## Interpretation

Choice information remains readable through a change in the rewarded rule. This supports a stable action-related representation, but does not establish successful rule learning or a causal contribution to adaptation. Independent neuron selection/testing is confirmed by the author. Controls for within-task coding strength and appropriate animal-level inference remain important to the final claim.

## References

[1] Bernardi et al. Cell 183, 954-967.e21 (2020). doi:10.1016/j.cell.2020.09.031.

[2] Fu et al. Science 376, eabm9922 (2022). doi:10.1126/science.abm9922.

[3] Tafazoli et al. Nature 650, 164-172 (2026). doi:10.1038/s41586-025-09805-2.

[4] Osako et al. Nature Neuroscience (2026). doi:10.1038/s41593-026-02410-0.

## Author-confirmed details

Figure 5 n = 8 denotes switches. RI/RD are defined within the conflict paradigm on trials independent of decoder evaluation; they are distinct from unisensory TI/TD groups. The supplementary TI/TD-to-RI/RD analysis is not numerically summarized in this first draft. Stimulation experiments are ongoing and are not included as completed results.

## Formatting preference

Arial 11 pt, single line spacing, black text, justified paragraphs, 0.5-inch margins. Original figure colors retained to preserve data-group identities. This working format is below COSYNE's currently specified 12-point body minimum.
