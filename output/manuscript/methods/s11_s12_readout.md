## Notation and preprocessing shared by the readout analyses

The two tasks of a species are indexed by $c \in \{1, 2\}$. Task 1 is the visual task in mice and the saccade task in macaques, and task 2 is the auditory task in mice and the pursuit task in macaques. Trials are indexed by $k$, neurons by $i$, and the choice label of trial $k$ is $y_k \in \{0, 1\}$, with 0 for a left and 1 for a right choice. In mice, $y_k$ is the direction of the turn at the T-intersection, and correct and error trials were both used. In macaques, $y_k$ is the hemifield of the movement measured from the eye trace (right, 315°, 0° and 45°; left, 135°, 180° and 225°), trials toward 90° and 270° were excluded, and only correct trials were analysed (see Macaque trial selection). The number of trials of task $c$ is $K_c$.

**Mouse activity for the readouts.** For every trial, the ΔF/F trace of each neuron was cut into three segments that were concatenated into a 179-frame array: the first 60 frames after trial start, the 45 frames (3 s) before turn onset, and the 74 frames of the inter-trial interval (ITI) that followed the turn. Each trial was expressed relative to the end of the preceding ITI,

$$ r_{ik}(t) = 100\left[\Delta F/F_{ik}(t) - b_{i,k-1}\right], \qquad b_{i,k-1} = \frac{1}{15}\sum_{t'=165}^{179} \Delta F/F_{i,k-1}(t') $$ {#eq:baseline}

{noindent}where $t$ indexes the 179 frames and $b_{i,k-1}$ is the mean ΔF/F of neuron $i$ over the last 15 frames of the preceding trial in the session (the first trial of a session used its own first 15 frames). The result was smoothed along time within each trial with a Gaussian kernel of s.d. 0.8 frames. Images were acquired at 15.6 frames s^−1^, so one frame is 64 ms.

**Macaque activity for the readouts.** Spikes of every unit that passed quality control were counted in 25-ms bins from 400 ms before to 400 ms after movement onset (32 bins) and divided by the bin width to give firing rates, $r_{ik}(t)$, in spikes s^−1^.

**Time axes and decision windows.** For the readouts of Fig. 2 and Extended Data Fig. 2, the mouse time axis comprised 135 frames: the first 45 frames after trial start, the 45 frames before turn onset and the 45 frames after it. The macaque time axis comprised the 32 bins around movement onset. The decision window $\mathcal{W}$ was the 15 frames from 2 to 1 s before turn onset in mice and the four bins from 50 ms before to 50 ms after movement onset in macaques.

**Normalization within each task.** Each neuron was z-scored separately within each task, using the mean and s.d. of its activity over all trials of that task and all time points of the time axis,

$$ z_{ik}(t) = \frac{r_{ik}(t) - \mu_{ic}}{\sigma_{ic}}, \qquad k \in \text{task } c $$ {#eq:zscore}

{noindent}(a neuron with zero s.d. was assigned $\sigma_{ic} = 1$). The feature of neuron $i$ on trial $k$ was its mean z-scored activity in the decision window, recentered by subtracting its mean over all trials of the same task,

$$ \tilde{x}_{ik} = \bar{z}_{ik} - \frac{1}{K_c}\sum_{k' \in c} \bar{z}_{ik'}, \qquad \bar{z}_{ik} = \frac{1}{|\mathcal{W}|}\sum_{t \in \mathcal{W}} z_{ik}(t) $$ {#eq:recenter}

{noindent}and $\tilde{\mathbf{x}}_k$ denotes the vector of these features over the neurons of a population. Recentering uses no labels. It removes any difference in mean activity between the two tasks, so that a readout transferred from one task to the other is not displaced by a uniform change in activity between tasks.

**Populations, trials and units of analysis.** A mouse population was every imaged neuron of a session (692–2,325 neurons; 39 sessions from 7 mice). The trials were every visual-task and auditory-task trial with a recorded choice, and a session was required to have at least 5 trials of each task (no session was excluded). A macaque population was every unit on one probe that passed spike-sorting quality control. Trials were kept if they were correct, fell within the stable part of that probe's recording, had a measured movement direction and carried a hemifield label. A probe entered the analysis if it had at least 5 units, at least 40 labelled trials in each task and at least 10 trials of each choice in each task, which all 48 probes met (11–494 units per probe; 26 sessions from 2 macaques). Probes were analysed separately and their values were averaged within a session before any statistical test, so that the session was the unit of analysis in both species.

## Population choice readout and transfer across tasks

**Coding-direction readout.** Choice was read out from a population with a coding-direction readout [ref: Li, Daie, Svoboda & Druckmann 2016]. Given a set of training trials, the coding direction was the difference between the mean feature vectors of right-choice and left-choice trials, normalized to unit $L_1$ norm,

$$ \mathbf{w} = \frac{\bar{\mathbf{x}}_{1} - \bar{\mathbf{x}}_{0}}{\lVert \bar{\mathbf{x}}_{1} - \bar{\mathbf{x}}_{0} \rVert_1}, \qquad \bar{\mathbf{x}}_{y} = \frac{1}{|\mathcal{T}_y|}\sum_{k \in \mathcal{T}_y} \tilde{\mathbf{x}}_k $$ {#eq:cd}

{noindent}where $\mathcal{T}_y$ is the set of training trials with choice $y$. Each trial was projected onto the coding direction, $p_k = \mathbf{w}^{\top}\tilde{\mathbf{x}}_k$. The threshold was the midpoint between the mean projections of the two choices in the training trials, and the sign was set so that right-choice trials fell on the positive side,

$$ \theta = \tfrac{1}{2}\left(\bar{p}_{1} + \bar{p}_{0}\right), \qquad s = \begin{cases} +1 & \bar{p}_{1} \ge \bar{p}_{0} \\ -1 & \text{otherwise} \end{cases} $$ {#eq:threshold}

{noindent}with $\bar{p}_y$ the mean projection of training trials with choice $y$. A test trial was read out as a right choice if $s\,(p_k - \theta) > 0$ and as a left choice otherwise, and accuracy was the fraction of test trials read out correctly,

$$ A = \frac{1}{|\mathcal{E}|}\sum_{k \in \mathcal{E}} \mathbb{1}\!\left[\, \mathbb{1}\!\left[s\,(\mathbf{w}^{\top}\tilde{\mathbf{x}}_k - \theta) > 0\right] = y_k \right] $$ {#eq:accuracy}

{noindent}where $\mathcal{E}$ is the set of test trials. The coding direction, threshold and sign were always estimated from training trials only.

**Within-task accuracy.** Within each task, trials were divided into five folds stratified by choice. The readout was estimated on four folds and tested on the fifth, the accuracy was averaged over the five test folds, and the within-task accuracy of the population, $A^{\text{within}}$, was the mean of the two tasks. The same fold assignment was used for every analysis of a population.

**Across-task accuracy and transfer.** To measure transfer, the readout was estimated on all trials of one task and applied unchanged, with the same coding direction, threshold and sign, to all trials of the other task. The across-task accuracy was the mean of the two directions of transfer,

$$ A^{\text{across}} = \tfrac{1}{2}\left(A^{1 \rightarrow 2} + A^{2 \rightarrow 1}\right) $$ {#eq:across}

{noindent}where $A^{c \rightarrow c'}$ is the accuracy on task $c'$ of the readout estimated on task $c$. Because the features of each task were recentered with that task's own mean (equation @eq:recenter), a readout applied to the other task was evaluated on features centered on that task's mean activity, without using its labels.

**Axis alignment.** The alignment of the two tasks' coding directions was measured by their cosine, $\cos(\mathbf{u}, \mathbf{v}) = \mathbf{u}^{\top}\mathbf{v} / (\lVert\mathbf{u}\rVert_2\,\lVert\mathbf{v}\rVert_2)$. Because a coding direction estimated from finite data is never perfectly aligned even with itself, alignment across tasks was compared with a split-half reference computed with the same amount of data. On each of 50 repetitions, the trials of each task were split at random into two halves, A and B, stratified by choice, and a coding direction was estimated from each half of each task ($\mathbf{w}_c^{A}$, $\mathbf{w}_c^{B}$). Within-task and across-task alignment were

$$ \alpha^{\text{within}} = \tfrac{1}{2}\left[\cos(\mathbf{w}_1^{A}, \mathbf{w}_1^{B}) + \cos(\mathbf{w}_2^{A}, \mathbf{w}_2^{B})\right], \qquad \alpha^{\text{across}} = \tfrac{1}{2}\left[\cos(\mathbf{w}_1^{A}, \mathbf{w}_2^{A}) + \cos(\mathbf{w}_1^{B}, \mathbf{w}_2^{B})\right] $$ {#eq:alignment}

{noindent}each averaged over the 50 repetitions. Both quantities compare coding directions estimated from half of a task's trials, so a difference between them reflects a difference in direction rather than a difference in estimation noise.

**Example sessions and neurons (Fig. 2c,d,g,h).** One example session per species was chosen by rule. For each session, the readout was estimated on task 1, and its cross-validated within-task accuracy on task 1 and its across-task accuracy on task 2 were computed. Among sessions with within-task accuracy of at least 0.80 (mice) or 0.70 (macaques), across-task accuracy of at least 0.60 (mice) or 0.55 (macaques), and at least 40 trials in each task, the session whose partial transfer, $(A^{1\rightarrow 2} - 0.5)/(A^{\text{within}}_1 - 0.5)$, was closest to 0.5 was chosen, with ties resolved toward more trials. The example neurons were the two neurons with the largest positive and the two with the largest negative weights in the task-1 coding direction, and their traces show the mean z-scored activity on right-choice and left-choice trials of task 1 (smoothed for display with a Gaussian kernel of s.d. 2 frames in mice). For the single-trial projections, the z-scored activity of every trial at every time point was projected onto the task-1 coding direction estimated from all task-1 trials, and the grand mean over trials and time points was subtracted. The dashed line marks the midpoint of the mean projections of the two choices within the decision window. Means and s.e.m. were computed over all trials of each choice (mouse means smoothed for display with a Gaussian kernel of s.d. 3 frames), and at most 40 randomly chosen single trials per choice are drawn.

**Pooled projections (Fig. 2e,i).** For each session and each direction of transfer ($a \rightarrow b$), held-out projections were computed with the fold-wise readouts of the within-task analysis. A task-$a$ trial in test fold $f$ received the signed, threshold-centered projection on the readout estimated from the other folds, $q_k = s_f(\mathbf{w}_f^{\top}\tilde{\mathbf{x}}_k - \theta_f)$. The trials of task $b$ were divided into five folds stratified by choice, and the trials in fold $f$ of task $b$ were scored with the same readout $(\mathbf{w}_f, \theta_f, s_f)$. All projections of a direction were divided by the s.d. of the task-$a$ projections onto the coding direction estimated from all task-$a$ trials, so that both directions were in units of the training task's spread. Projections were pooled over the two directions and over all sessions. In macaques, each trial of a session recorded on two probes was weighted by 1/2, so that every session contributed equally. The pooled accuracy was the (weighted) fraction of trials for which the sign of $q_k$ matched the choice.

**Accuracy through the trial (Extended Data Fig. 2b).** At each time point $t$ of the time axis, the features were the z-scored activity averaged over $t \pm 2$ frames (mice) or taken at bin $t$ (macaques) and recentered within each task as in equation @eq:recenter. Within-task and across-task accuracies were computed at each time point exactly as above, with the same folds, and averaged over sessions.

**Accuracy against population size (Extended Data Fig. 2h).** For each population size $n \in \{5, 10, 20, 40, 80, 160, 320\}$ no larger than the population, $n$ neurons were drawn at random without replacement, within-task and across-task accuracies were computed on the drawn neurons with the session's folds, and the accuracies were averaged over 10 draws. Means and s.e.m. were taken over the sessions that had at least $n$ neurons, and sizes reached by fewer than half of the sessions are not shown.

**Per-animal summaries (Extended Data Fig. 2a).** Session values were grouped by animal, and within-task and across-task accuracies were compared within each animal that contributed at least 3 sessions.

**Statistics.** Within-task and across-task accuracies, and within-task and across-task alignment, were compared across sessions with two-sided Wilcoxon signed-rank tests (n = 39 mouse sessions and 26 macaque sessions, macaque probes averaged within each session).
