## Neural activity used in the readouts

**Mice.** For every trial, the ΔF/F trace of each neuron was cut into three segments, the first 60 frames after trial start, the 45 frames (3 s) before turn onset and the 74 frames of the inter-trial interval (ITI) that followed, and each trial was expressed relative to the end of the preceding ITI,

$$ r_{ik}(t) = 100\left[\Delta F/F_{ik}(t) - b_{i,k-1}\right] $$ {#eq:baseline}

{noindent}where $b_{i,k-1}$ is the mean ΔF/F of neuron $i$ over the last 15 frames of the preceding trial (the first trial of a session used its own first 15 frames). Traces were smoothed with a Gaussian kernel of s.d. 0.8 frames. Images were acquired at 15.6 frames s^−1^. Correct and error trials of the visual and auditory tasks were used, and the choice label of a trial, $y_k \in \{0, 1\}$, was the direction of the turn (left, right). The decision window was 2 to 1 s before turn onset.

**Macaques.** Spikes of every unit that passed quality control were counted in 25-ms bins around movement onset on correct trials and converted to firing rates. The choice label was the hemifield of the measured movement direction (right, 315°, 0° and 45°; left, 135°, 180° and 225°; trials toward 90° and 270° excluded). The decision window was 50 ms before to 50 ms after movement onset.

**Normalization.** Unless stated otherwise, each neuron was z-scored separately within each task, $z_{ik} = (r_{ik} - \mu_{ic})/\sigma_{ic}$, with the mean and s.d. taken over all trials of task $c$, and its mean in the decision window was recentered by subtracting its mean over the trials of the same task. The feature vector of trial $k$ over the neurons of a population is written $\mathbf{x}_k$. This step uses no labels and removes any difference in mean activity between tasks, so that a readout transferred from one task to the other is not displaced by a uniform change in activity. The session was the unit of analysis in both species. In Fig. 2, each macaque probe was analysed separately and the two probes of a session were averaged. In all other analyses the units of both probes of a session formed one population.

## Population choice readout and transfer across tasks

**Readout.** Choice was read out with a coding-direction readout [ref: Li et al. 2016]. From a set of training trials, the coding direction was the difference between the mean feature vectors of right-choice and left-choice trials,

$$ \mathbf{w} = \frac{\bar{\mathbf{x}}_{1} - \bar{\mathbf{x}}_{0}}{\lVert \bar{\mathbf{x}}_{1} - \bar{\mathbf{x}}_{0} \rVert} $$ {#eq:cd}

{noindent}and the threshold was the midpoint between the mean projections, $p_k = \mathbf{w}^{\top}\mathbf{x}_k$, of the two choices in the training trials,

$$ \theta = \tfrac{1}{2}\left(\bar{p}_{1} + \bar{p}_{0}\right), \qquad \hat{y}_k = \mathbb{1}\!\left[\,s\,(p_k - \theta) > 0\,\right] $$ {#eq:threshold}

{noindent}with the sign $s = \pm 1$ set on the training trials so that right-choice trials fell on the positive side. Accuracy was the fraction of test trials read out correctly. All parameters of the readout were estimated from training trials only.

**Within-task and across-task accuracy.** Within-task accuracy was cross-validated within each task with five folds stratified by choice and averaged over the two tasks. To measure transfer, the readout was estimated on all trials of one task and applied unchanged, with the same coding direction, threshold and sign, to all trials of the other task. Across-task accuracy was the mean of the two directions of transfer,

$$ A^{\text{across}} = \tfrac{1}{2}\left(A^{1 \rightarrow 2} + A^{2 \rightarrow 1}\right) $$ {#eq:across}

{noindent}where $A^{c \rightarrow c'}$ is the accuracy on task $c'$ of the readout estimated on task $c$.

**Axis alignment.** The alignment of the two tasks' coding directions was their cosine. Because coding directions estimated from finite data are never perfectly aligned even within a task, across-task alignment was compared with a split-half reference computed from the same amount of data. On each of 50 repetitions, the trials of each task were split into two halves stratified by choice and a coding direction was estimated from each half. Within-task alignment was the mean cosine between the two halves of the same task, and across-task alignment the mean cosine between halves of different tasks.

**Variants.** The same readout was applied at every time point of the trial (Extended Data Fig. 2b), to random subsets of 5–320 neurons (10 draws per size; Extended Data Fig. 2h), to the two vertical directions in macaques (Extended Data Fig. 2c), to all neurons of one encoding-model group (Extended Data Fig. 3e,j) and, trained on correct trials only, to held-out correct and error trials (Extended Data Fig. 2g). Task identity was read out with the same procedure from activity z-scored over both tasks together, without recentering (Extended Data Fig. 2e,f). The eight-direction readout of Extended Data Fig. 2d was a linear support vector machine (one-vs-rest, regularization chosen by nested cross-validation, directions balanced within each task).

## Encoding model and choice neurons

**Model.** The activity of every neuron was modelled with a Poisson generalized linear model (GLM) implemented in TensorFlow, with the same statistical model, regularization, optimization and cross-validation in both species. For neuron $i$ and time bin $t$,

$$ y_i(t) \sim \mathrm{Poisson}\!\left(\mu_i(t)\right), \qquad \mu_i(t) = \exp\!\left(w_{i,0} + \mathbf{d}(t)^{\top}\mathbf{w}_i\right) $$ {#eq:glm}

{noindent}where $\mathbf{d}(t)$ is the design vector, $\mathbf{w}_i$ the weights and $w_{i,0}$ the intercept. In mice, $y_i(t)$ was the deconvolved activity (OASIS, AR(1) model; values below 0.05 set to zero, multiplied by 10 and smoothed with a Gaussian kernel of s.d. 5 frames) at 15.6 frames s^−1^. In macaques, it was the spike count in 40-ms bins from 200 ms before target onset to 1,500 ms after it (1,350 ms in monkey Y). Behavioral variables were expanded in raised-cosine basis functions [ref: Pillow et al. 2008; Park et al. 2014], and every column of the design matrix was z-scored.

**Predictors.** The mouse model had 150 columns in nine groups: maze position, running velocity (four rectified components), visual context, visual stimulus (signed by grating orientation), auditory context, auditory stimulus (signed by sound location), choice-specific place fields along the stem (truncated at turn onset), turn onset (left and right) and outcome (correct and error). The macaque model had 228 columns in 16 groups (208 columns in 15 groups in monkey Y): target onset, movement onset, go cue, reward, target offset, a sustained component spanning the trial, catch-up saccades and their direction, eye position and eye velocity with lags, task context, target-step direction, delay, and movement direction. Direction entered through its first two circular harmonics, $[\cos\phi, \sin\phi, \cos 2\phi, \sin 2\phi]$, multiplied by the target-locked, movement-locked and sustained kernels, and was parameterized as a component shared by the two tasks plus a component that differed between them, $\mathbf{w}^{\text{dir}}_{\text{saccade}} = \mathbf{w}^{\text{shared}} + \mathbf{w}^{\text{diff}}$ and $\mathbf{w}^{\text{dir}}_{\text{pursuit}} = \mathbf{w}^{\text{shared}} - \mathbf{w}^{\text{diff}}$. The groups, bases and windows are listed in Supplementary Tables 2 and 3.

**Fitting.** Weights were estimated by minimizing the Poisson negative log-likelihood with a group-lasso penalty and a smoothness penalty on adjacent basis weights [ref: Peron et al. 2015],

$$ (\hat{\mathbf{w}}_i, \hat{w}_{i,0}) = \underset{\mathbf{w}_i,\, w_{i,0}}{\arg\min}\left[\sum_{t}\left(\mu_i(t) - y_i(t)\log\mu_i(t)\right) + \lambda\sum_{g}\sqrt{p_g}\,\lVert\mathbf{w}_{i,g}\rVert_2 + \alpha\,\mathbf{w}_i^{\top}\mathbf{P}\,\mathbf{w}_i\right] $$ {#eq:objective}

{noindent}where $\mathbf{w}_{i,g}$ are the weights of predictor group $g$ of size $p_g$, $\mathbf{P}$ is block diagonal with one discrete second-difference matrix per group, and $\alpha = 0.1$. The objective was minimized with Adam (learning rate $10^{-3}$) along the path $\lambda \in \{10^{-1}, \ldots, 10^{-5}\}$ with warm starts. Within each task, trials were balanced (choices in mice, directions in macaques) and split into 70% training and 30% test trials, and $\lambda$ was chosen for each neuron by threefold cross-validation over training trials, with the weights estimated on the first fold at the selected $\lambda$ used for the test set.

**Performance and lesions.** Performance was the fraction of Poisson deviance explained on the test trials,

$$ \mathrm{FDE}_i = 1 - \frac{\sum_{t} d\!\left(y_i(t), \hat{\mu}_i(t)\right)}{\sum_{t} d\!\left(y_i(t), \bar{y}_i\right)}, \qquad d(y, \mu) = 2\left[\,y\log\frac{y}{\mu} - (y - \mu)\right] $$ {#eq:fde}

{noindent}where $\bar{y}_i$ is the mean response over the test bins, with negative values set to zero. A neuron was task-responsive if its FDE exceeded 0.10 (mouse) or 0.05 (macaque). The unique contribution of each predictor group was the loss in test FDE when the group was removed and the model refitted, $\Delta\mathrm{FDE}_{i,g} = \mathrm{FDE}_i^{\text{full}} - \mathrm{FDE}_i^{-g}$.

**Choice neurons.** Predictor groups were merged into functional groups (mice: choice, kinematics, visual, auditory, outcome; macaques: direction, movement, kinematics, target, task context, reward; Supplementary Tables 2 and 3), and the contribution of a functional group was the sum of its members' unique contributions, each clipped at zero. Each task-responsive neuron was assigned to the functional group with the largest contribution, or labelled mixed if the second-largest contribution reached 90% of the largest. Choice neurons were the neurons assigned to the choice group in mice (8,187 of 25,114 task-responsive neurons) and to the direction group in macaques (1,123 of 4,151 task-responsive units that passed quality control).

## Cross-task generalization index and TI, Int and TD neurons

**Index.** For each choice neuron, the activity on each trial, $a_{ik}$, was its mean activity in [the first 60 frames of the trial and the frames from 2 s before to 1 s after turn onset — see note to authors] in mice and its spike count from 50 ms before to 50 ms after movement onset in macaques, without normalization. A one-neuron readout placed a threshold at the midpoint between the mean activity on left-choice and right-choice training trials, with its sign set by their difference. The cross-task generalization index was the mean accuracy of this readout when fitted on all trials of one task and applied to all trials of the other,

$$ g_i = \tfrac{1}{2}\left(A_i^{1 \rightarrow 2} + A_i^{2 \rightarrow 1}\right) $$ {#eq:index}

{noindent}Values above 0.5 mean that the neuron keeps its choice preference across tasks, values near 0.5 that it carries no transferable choice information, and values below 0.5 that its preference reverses.

**Labels.** For each species, the indices of all choice neurons were pooled over sessions, and neurons in the bottom 20% were labelled task-dependent (TD), those in the top 20% task-independent (TI) and the rest intermediate (Int). The labels mark the two ends of one continuous distribution. To keep labels independent of the trials on which populations were evaluated, the trials of each session were split into two halves balanced within each task × choice combination, labels were computed on one half and every readout built from them was trained and tested on the other half. Both assignments of the halves and 10 random splits were used, and results were averaged over them. Index distributions (Fig. 4e,k) were computed on all trials.

## Readouts from subpopulations

The readouts of this section used the single-trial activity $a_{ik}$ of the decode half, z-scored within each task, with the coding direction of equation @eq:cd normalized to unit length. Each required at least 8 trials of each choice in each task.

**Composition and transfer.** To relate a session's composition to its transfer without using the same neurons for both, the labelled choice neurons of a session were split into two halves. The percentage of TI (or TD) neurons was counted in one half and the population readout was built from the other, both ways, over 10 random neuron splits (sessions with at least 12 choice neurons). Accuracy was regressed on the percentage across sessions, with the slope reported per 10 percentage points.

**Matched subsets and titration.** Populations of equal size, $n = \min(n_{\text{TI}}, n_{\text{TD}}) \ge 6$, were built from TI neurons only, TD neurons only or choice neurons drawn at random from all labels (five draws). For titration, populations of 10 neurons contained $k \in \{0, 2, \ldots, 10\}$ TD (or TI) neurons and $10 - k$ neurons drawn from the session's other choice neurons, and accuracy was regressed on the percentage in each session to give one slope per session, expressed per 10 percentage points.

**Removal.** Every TI or every TD neuron was removed from the full choice population of a session (at least 12 choice neurons and 6 remaining), and the readout was retrained on the remaining neurons. Each removal was compared with removing the same number of choice neurons at random (50 draws),

$$ \Delta A = A_{-\text{TI}} - A_{-\text{random}} $$ {#eq:removal}

{noindent}and likewise for TD, for within-task choice accuracy, across-task choice accuracy and the choice × task interaction.

**Choice × task interaction.** Trials were grouped into the four combinations of task and choice and balanced by subsampling, and each neuron was z-scored over both tasks together so that differences between tasks were preserved. The choice × task interaction (XOR) was the dichotomy that places task 1 left and task 2 right on one side and task 1 right and task 2 left on the other, that is, the part of the choice code that depends on the task. It was read out with a nearest-centroid readout on the mean activity of each side (five folds by trial position, 50 balanced draws) and scored by balanced accuracy.
