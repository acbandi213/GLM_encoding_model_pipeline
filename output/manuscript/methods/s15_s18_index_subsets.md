## Cross-task generalization index of single neurons

**Trials and activity.** The index and every analysis built on it (Figs. 3e,g and 4, Extended Data Figs. 4–7) used the choice neurons of each session. In mice, the trials were all visual-task and auditory-task trials, correct and error, and the activity of a neuron on trial $k$, $a_{ik}$, was the mean of its activity (equation @eq:baseline) over [the first 60 frames of the trial and the frames from 2 s before to 1 s after turn onset — see note to authors]. In macaques, $a_{ik}$ was the spike count of unit $i$ from 50 ms before to 50 ms after movement onset on correct trials, the units of the two probes of a session were combined into one population, and trials falling outside the stable recording of either probe were excluded. Activity was not normalized for the index.

**One-neuron readout.** For neuron $i$ and a set of training trials, a threshold readout was placed at the midpoint between the mean activity on left-choice and right-choice trials, with its sign given by their difference,

$$ \theta_i = \tfrac{1}{2}\left(m_{i,1} + m_{i,0}\right), \qquad s_i = \operatorname{sign}\!\left(m_{i,1} - m_{i,0}\right), \qquad \hat{y}_k = \mathbb{1}\!\left[\,s_i\,(a_{ik} - \theta_i) > 0\,\right] $$ {#eq:onethreshold}

{noindent}where $m_{i,y}$ is the mean of $a_{ik}$ over training trials with choice $y$ (with $s_i = +1$ if the two means were equal). Accuracy was the fraction of test trials read out correctly. Within-task accuracy, $A_{i,c}^{\text{within}}$, was cross-validated within task $c$ with $\min(5, n_{\min})$ folds stratified by choice, where $n_{\min}$ is the number of trials of the less frequent choice in that task. Across-task accuracy, $A_i^{c \rightarrow c'}$, was the accuracy on all trials of task $c'$ of the readout fitted on all trials of task $c$.

**Index.** The cross-task generalization index of neuron $i$ was the mean of its two across-task accuracies,

$$ g_i = \tfrac{1}{2}\left(A_i^{1 \rightarrow 2} + A_i^{2 \rightarrow 1}\right) $$ {#eq:index}

{noindent}The index was not folded about 0.5. Values above 0.5 mean that the threshold and sign learned in one task predict the choice in the other task, so the neuron keeps its choice preference. Values near 0.5 mean that the readout carries no choice information in the other task, and values below 0.5 mean that the neuron's choice preference is reversed between tasks. A neuron's index was set aside when it could not be computed (fewer than two trials of a choice in a task).

**Trial halves and labels.** To keep the labels of neurons independent of the trials on which populations were later evaluated, the trials of each session were split at random into two halves, A and B, balanced within each of the four task × choice combinations. The index was computed separately on each half and on all trials. For each species and each half, the indices of all choice neurons, pooled over sessions, were ranked and divided into equal-count bins (10 bins in mice, 5 in macaques). Neurons in the lowest 20% (the lowest two bins in mice, the lowest bin in macaques) were labelled task-dependent (TD), neurons in the highest 20% task-independent (TI), and the remainder intermediate (Int). With $\hat{F}$ the empirical distribution of the pooled index in that half,

$$ \text{TD:}\ g_i \le \hat{F}^{-1}(0.2), \qquad \text{TI:}\ g_i > \hat{F}^{-1}(0.8), \qquad \text{Int otherwise} $$ {#eq:tails}

{noindent}The labels mark the two ends of one continuous distribution, and the proportions are set by the rule. The labels from one half were used to build populations whose readouts were trained and tested on the trials of the other half, and both assignments of the halves were used (labels from A with readouts on B, and labels from B with readouts on A). Ten random splits were drawn per session, and every population result was averaged over the 10 splits and 2 assignments. The index distributions of Fig. 4e,k and their cuts (mouse, TD ≤ 0.481 and TI ≥ 0.664; macaque, TD ≤ 0.451 and TI ≥ 0.588) were computed on all trials.

## Population readout used with the labels

All population readouts in Fig. 4 and Extended Data Figs. 4 and 5 used a variant of the coding-direction readout of equations @eq:cd–@eq:accuracy applied to the single-trial activity $a_{ik}$ of the decode half. Each neuron was z-scored within each task over the decode trials. The coding direction was normalized to unit $L_2$ norm, $\mathbf{w} = (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0)/\lVert\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0\rVert_2$, so that right-choice trials project higher by construction, and the threshold was the midpoint of the mean projections of the two choices in the training trials. Within-task accuracy was cross-validated with five folds stratified by choice in each task and averaged over the two tasks, and across-task accuracy was the mean of the two directions of transfer (equation @eq:across). A readout required at least 8 trials of each choice in each task of the decode half.

## Session composition and transfer

**Neuron-split design (Fig. 4b,f,g,l,m; Extended Data Fig. 4a,b,g,h).** The relation between a session's composition and its transfer was measured without using the same neurons or trials for both. For each trial split and assignment, the labelled choice neurons of a session were divided at random into two halves of equal size. The percentage of TI (or TD) neurons was counted in one neuron half, using the labels from the label half of the trials, and the population readout was built from all neurons of the other neuron half and evaluated on the decode half of the trials. Both orders of the two neuron halves were used, 10 random neuron splits were drawn, and the percentages and accuracies were averaged per session over neuron splits, orders, trial splits and assignments. Sessions needed at least 12 labelled choice neurons (37 mouse sessions and 21 macaque sessions). Across-task accuracy (Fig. 4) or within-task accuracy (Extended Data Fig. 4) was regressed on the percentage across sessions by least squares, and the slope is reported per 10 percentage points with the Pearson correlation coefficient and its two-sided $P$ value.

**Behavioral accuracy and composition (Extended Data Fig. 4c,i).** [Source analysis to be identified: the percentage of TI neurons among a session's choice neurons was correlated with the session's behavioral accuracy; the notebook that produced these panels is not in the figure notebooks.]

## Matched subsets and titration

**Size-matched subsets (Fig. 4c,h,n; Extended Data Fig. 4d,j).** For each session, trial split and assignment, populations of equal size $n = \min(n_{\text{TI}}, n_{\text{TD}})$ were built from TI neurons only, from TD neurons only and from choice neurons drawn at random from all labelled choice neurons of the session (TI, Int and TD), where $n_{\text{TI}}$ and $n_{\text{TD}}$ are the numbers of TI and TD neurons by the labels of that half. Sessions with $n < 6$ were excluded (35 mouse sessions and 15 macaque sessions). Each subset was drawn five times (the larger of the TI and TD groups was subsampled, and the random subset was redrawn each time), the readout was trained and tested on the decode half, and accuracies were averaged over draws, trial splits and assignments. TD-only and TI-only accuracies were each compared with random-subset accuracy across sessions with two-sided Wilcoxon signed-rank tests.

**Titration (Fig. 4d,i,j,o,p; Extended Data Fig. 4e,f,k,l).** Populations of 10 neurons were built with $k \in \{0, 2, 4, 6, 8, 10\}$ neurons drawn from the TD (or TI) neurons of the session and $10 - k$ neurons drawn from its other labelled choice neurons (for the TD titration, Int and TI neurons; for the TI titration, Int and TD neurons). A level was skipped when the session could not supply the required numbers. Each population was drawn five times, and accuracies were averaged over draws, trial splits and assignments. For each session with at least three levels, accuracy was regressed on the percentage $\pi = 10k$ by least squares, and the slope was expressed per 10 percentage points, that is, per neuron exchanged,

$$ \beta = 10 \cdot \frac{\sum_{\ell}(\pi_{\ell} - \bar{\pi})(A_{\ell} - \bar{A})}{\sum_{\ell}(\pi_{\ell} - \bar{\pi})^{2}} $$ {#eq:slope}

{noindent}where $\ell$ indexes the available levels and $A_\ell$ is the accuracy at level $\ell$. Slopes were tested against zero across sessions with two-sided Wilcoxon signed-rank tests. Mean curves show the levels reached by at least five sessions.

## Removal analysis and the choice × task interaction

**Removal (Extended Data Fig. 5).** For each session, trial split and assignment, the readout was trained and tested on the decode half with all labelled choice neurons of the session (the full population) and again after removing every TI neuron or every TD neuron, labelled on the other half. As a control for the number of neurons removed, the same number of neurons was removed at random from the full population (any label), with 50 random draws. Sessions needed at least 12 labelled choice neurons, at least 6 neurons remaining after a removal and at least 8 decode trials in each task × choice combination (37 mouse sessions and 21 macaque sessions). The change in accuracy was measured relative to the full population and relative to the size-matched random removal,

$$ \Delta A_{\text{full}} = A_{-\text{TI}} - A_{\text{all}}, \qquad \Delta A_{\text{random}} = A_{-\text{TI}} - A_{-\text{random}} $$ {#eq:removal}

{noindent}and likewise for TD, with every quantity averaged over trial splits and assignments (and over draws for random removal) before the difference was taken. $\Delta A_{\text{random}}$ was tested against zero across sessions with two-sided Wilcoxon signed-rank tests. Changes were computed for within-task choice accuracy, across-task choice accuracy and the choice × task interaction defined below.

**Dichotomy readouts.** The decode-half trials were grouped into the four combinations of task and choice (task 1 left, task 1 right, task 2 left, task 2 right). Because choice, task and their interaction are read out from activity pooled over tasks, each neuron was z-scored over all decode trials of both tasks together, which preserves differences in mean activity between tasks. A balanced set of trials was drawn with $n_{\min}$ trials from each combination, where $n_{\min}$ is the smallest of the four counts. Each dichotomy assigned the four combinations to two sides. The choice × task interaction (XOR) placed task 1 left and task 2 right on one side and task 1 right and task 2 left on the other,

$$ \text{XOR}:\ \{(1, \mathrm{L}), (2, \mathrm{R})\}\ \text{vs}\ \{(1, \mathrm{R}), (2, \mathrm{L})\} $$ {#eq:xor}

{noindent}so that it is the part of the choice code that depends on the task. The readout averaged the mean activity vectors of the two combinations on each side, $\boldsymbol{\nu}_{+}$ and $\boldsymbol{\nu}_{-}$, took the unit vector $\mathbf{w} = (\boldsymbol{\nu}_{+} - \boldsymbol{\nu}_{-})/\lVert\boldsymbol{\nu}_{+} - \boldsymbol{\nu}_{-}\rVert_2$ and placed the threshold at the midpoint of the projections of $\boldsymbol{\nu}_{+}$ and $\boldsymbol{\nu}_{-}$. Trials were assigned to five folds by their position within each combination, the readout was estimated on four folds and tested on the fifth, and performance was the balanced accuracy,

$$ A^{\text{bal}} = \tfrac{1}{2}\left[\Pr(\hat{z} = + \mid z = +) + \Pr(\hat{z} = - \mid z = -)\right] $$ {#eq:balacc}

{noindent}where $z$ is the side of a trial and $\hat{z}$ the side read out, averaged over the five folds and over 50 balanced draws.
