import numpy as np
import os 
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import savgol_filter, find_peaks
from sklearn.preprocessing import MinMaxScaler
import warnings
from scipy import stats
import seaborn as sns
import scipy.ndimage
import scipy.stats as stats
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ranksums
from numba import jit
import matplotlib as mpl
import random
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from typing import List, Tuple, Dict, Literal
from sklearn.pipeline import Pipeline

class load_neural_data:
    def __init__(self):
        pass

    def load_and_combine_neuraldata(self, mouse_ID, date1, date2=None):
        def load_non_aligned_neuraldata(mouse_ID, date):
            save_path_df = f'/Volumes/Akhil Data/Akhil/ProcessedData/{mouse_ID}/{date}/task_df_pruned.csv'
            task_df = pd.read_csv(save_path_df)
            path = f'/Volumes/Akhil Data/Akhil/ProcessedData/{mouse_ID}/{date}/spikes/'
            fall_dff_path = os.path.join(path, "Fall_dff.mat")
            fall_deconv_path = os.path.join(path, "Fall_deconvsig.mat")
            #with h5py.File(fall_dff_path, 'r') as f:
            #    dff = f['/dff'][:]
            #with h5py.File(fall_deconv_path, 'r') as f:
            #    deconv = f['/deconvsig'][:]
            # Load dff data
            with open(f'{path}/processed_activity_py.pkl', 'rb') as f:  # Open the file in read-binary mode
                processed_activity = pickle.load(f)  # Load the data from the file
            dff = processed_activity['dff']
            dff_data = np.load(f'/Volumes/Akhil Data/Akhil/ProcessedData/{mouse_ID}/{date}/neural_activity_windows_dff.npz')
            baseline_dff = dff_data['baseline']
            stimulus_dff = dff_data['stimulus']
            choice_dff = dff_data['choice']
            iti_dff = dff_data['iti']
            
            return task_df, dff, baseline_dff, stimulus_dff, choice_dff, iti_dff

        def matched_rois(mouse_ID, date):
            path = f'/Volumes/Akhil Data/Akhil/ProcessedData/{mouse_ID}/{date}/spikes/'
            matched_rois_path = os.path.join(path, "matched_rois.mat")
            try:
                data = loadmat(matched_rois_path)
                matched_rois = data['roiMatchData']
                return matched_rois
            except Exception as e:
                print(f"Error loading file: {e}")
                return None

        def get_matched_cell_indices(matched_rois, dff_shape, dff2_shape):
            n_cells_dff = dff_shape[1]
            n_cells_dff2 = dff2_shape[1]
            
            dff_indices = []
            dff2_indices = []
            
            for roi_data in matched_rois:
                session_mapping = roi_data['allSessionMapping'][0]
                for mapping in session_mapping:
                    session1_cell_id = mapping[0]
                    session2_cell_id = mapping[1]
                    
                    dff_index = session1_cell_id - 1
                    dff2_index = session2_cell_id - 1
                    
                    if 0 <= dff_index < n_cells_dff and 0 <= dff2_index < n_cells_dff2:
                        dff_indices.append(dff_index)
                        dff2_indices.append(dff2_index)
            
            return dff_indices, dff2_indices

        task_df1, dff1, baseline_dff1, stimulus_dff1, choice_dff1, iti_dff1 = load_non_aligned_neuraldata(mouse_ID, date1)
    
        if date2 is None:
            return task_df1, dff1, baseline_dff1, stimulus_dff1, choice_dff1, iti_dff1
        else:
            task_df2, dff2, baseline_dff2, stimulus_dff2, choice_dff2, iti_dff2 = load_non_aligned_neuraldata(mouse_ID, date2)
            matched_rois_data = matched_rois(mouse_ID, date2)
            dff1_indices, dff2_indices = get_matched_cell_indices(matched_rois_data, dff1.shape, dff2.shape)
            print(len(dff1_indices), len(dff2_indices))
            combined_dff = np.concatenate((dff1[dff1_indices, :], dff2[dff2_indices, :]), axis=1)
            combined_baseline_dff = np.concatenate((baseline_dff1[:, :, dff1_indices], baseline_dff2[:, :, dff2_indices]), axis=0)
            combined_stimulus_dff = np.concatenate((stimulus_dff1[:, :, dff1_indices], stimulus_dff2[:, :, dff2_indices]), axis=0)
            combined_choice_dff = np.concatenate((choice_dff1[:, :, dff1_indices], choice_dff2[:, :, dff2_indices]), axis=0)
            combined_iti_dff = np.concatenate((iti_dff1[:, :, dff1_indices], iti_dff2[:, :, dff2_indices]), axis=0)
            
            return task_df1, task_df2, combined_dff, combined_baseline_dff, combined_stimulus_dff, combined_choice_dff, combined_iti_dff
    
    def normalize_activity_current_trial(self, all_activity, sigma=1):
        """
        Normalize and smooth neural activity data with a Gaussian filter.
        
        Args:
            all_activity (np.ndarray): Array of shape (n_trials, n_frames, n_neurons)
            sigma (float): Standard deviation for Gaussian kernel (default=2)
        
        Returns:
            np.ndarray: Normalized and smoothed activity array
        """
        n_trials, n_frames, n_neurons = all_activity.shape
        normalized_activity = np.zeros_like(all_activity)

        # Iterate over each trial
        for trial in range(n_trials):
            # Get the baseline activity for the current trial (first 15 frames)
            baseline_activity = all_activity[trial, :15, :]
            
            # For each neuron
            for neuron in range(n_neurons):
                # Get the baseline trace for this neuron
                neuron_baseline = baseline_activity[:, neuron]
                mean_baseline = np.mean(neuron_baseline)
                
                # Get full trial data
                trial_data = all_activity[trial, :, neuron]
                
                # Subtract baseline
                for t, baseline_value in enumerate(neuron_baseline):
                    normalized_activity[trial, t, neuron] = trial_data[t] - baseline_value
                
                normalized_activity[trial, len(neuron_baseline):, neuron] = (
                    trial_data[len(neuron_baseline):] - mean_baseline
                ) * 100
                
                # Apply Gaussian smoothing to the entire trial
                normalized_activity[trial, :, neuron] = gaussian_filter1d(
                    normalized_activity[trial, :, neuron], 
                    sigma=sigma
                )

        return normalized_activity
        
    def normalize_activity_previous_trial(self, all_activity, sigma=1):
        """
        Normalize and smooth neural activity data with a Gaussian filter.
        Uses last 15 frames from previous trial as baseline.
        Vectorized implementation for better performance.
        
        Args:
            all_activity (np.ndarray): Array of shape (n_trials, n_frames, n_neurons)
            sigma (float): Standard deviation for Gaussian kernel (default=1)
        
        Returns:
            np.ndarray: Normalized and smoothed activity array
        """
        n_trials, n_frames, n_neurons = all_activity.shape
        normalized_activity = np.zeros_like(all_activity)
        
        # Handle first trial separately using its own first 15 frames
        baseline_first = np.mean(all_activity[0, :15, :], axis=0)  # Shape: (n_neurons,)
        normalized_activity[0] = (all_activity[0] - baseline_first[None, :]) * 100
        
        # For all other trials, use last 15 frames of previous trial
        baselines = np.mean(all_activity[:-1, -15:, :], axis=1)  # Shape: (n_trials-1, n_neurons)
        normalized_activity[1:] = (all_activity[1:] - baselines[:, None, :]) * 100
        
        # Apply Gaussian smoothing along time axis for all trials and neurons
        for trial in range(n_trials):
            normalized_activity[trial] = gaussian_filter1d(
                normalized_activity[trial], 
                sigma=sigma, 
                axis=0
            )
            
        return normalized_activity

class avc_analysis:
    def __init__(self):
        pass
        
    def detect_calcium_transients(self, dff, fps=15, plot_example=False):
        """
        Detect calcium transients in dF/F traces.
        
        Args:
            dff (np.ndarray): Array of shape (n_neurons=2018, n_frames=40000) containing dF/F traces
            fps (float): Frames per second of recording
            plot_example (bool): If True, plots an example trace with detected peaks
        
        Returns:
            dict: Contains:
                'active_cells': Boolean array indicating which cells meet activity criteria
                'peak_times': List of arrays containing peak times for each cell
                'peak_amplitudes': List of arrays containing peak amplitudes for each cell
                'transient_rates': Array of transient rates per minute for each cell
        """
        n_neurons, n_frames = dff.shape
        mid_point = n_frames // 2
        
        # Initialize output arrays
        active_cells = np.zeros(n_neurons, dtype=bool)
        all_peak_times = []
        all_peak_amplitudes = []
        transient_rates = np.zeros(n_neurons)
        
        for neuron in range(n_neurons):
            # Get zero-mean dF/F trace
            trace = dff[neuron, :]
            zero_mean_trace = trace - np.mean(trace)
            
            # Calculate dF/F velocity (difference between consecutive frames)
            dff_velocity = np.diff(zero_mean_trace)
            velocity_std = np.std(dff_velocity)
            
            # Find peaks
            peaks, properties = find_peaks(zero_mean_trace, 
                                         height=0.5,  # Minimum peak height
                                         distance=int(fps/4))  # Minimum 250ms between peaks
            
            # Filter peaks based on amplitude criterion (>3.3 times std of velocity)
            peak_amplitudes = properties['peak_heights']
            valid_peaks = peaks[peak_amplitudes > 3.3 * velocity_std]
            valid_amplitudes = peak_amplitudes[peak_amplitudes > 3.3 * velocity_std]
            
            # Calculate transient rates for first and second half
            first_half_peaks = valid_peaks[valid_peaks < mid_point]
            second_half_peaks = valid_peaks[valid_peaks >= mid_point]
            
            duration_minutes = n_frames / fps / 60   # Total duration in minutes
            first_half_rate = len(first_half_peaks) / (duration_minutes/2)
            second_half_rate = len(second_half_peaks) / (duration_minutes/2)
            
            # Check if cell meets all criteria:
            # 1. >1 transient/minute in both halves
            # 2. Average peak amplitude > 5 times trace std
            if (first_half_rate > 1 and 
                second_half_rate > 1 and 
                np.mean(valid_amplitudes) > 3 * np.std(zero_mean_trace)):
                
                active_cells[neuron] = True
                transient_rates[neuron] = len(valid_peaks) / duration_minutes
            
            all_peak_times.append(valid_peaks)
            all_peak_amplitudes.append(valid_amplitudes)
            
            # Plot example if requested and this is an active cell
            if plot_example and active_cells[neuron]:
                plt.figure(figsize=(15, 5))
                time_sec = np.arange(n_frames) / fps
                plt.plot(time_sec, zero_mean_trace, 'b', label='dF/F')
                plt.plot(valid_peaks/fps, zero_mean_trace[valid_peaks], 'r.', 
                        markersize=10, label='Detected peaks')
                plt.xlabel('Time (seconds)')
                plt.ylabel('Zero-mean dF/F')
                plt.title(f'Neuron {neuron}: {len(valid_peaks)} transients, '
                         f'{transient_rates[neuron]:.2f} events/min')
                plt.legend()
                plt.show()
                break  # Only show one example
        
        results = {
            'active_cells': active_cells,
            'peak_times': all_peak_times,
            'peak_amplitudes': all_peak_amplitudes,
            'transient_rates': transient_rates
        }
        
        # Print summary statistics
        n_active = np.sum(active_cells)
        print(f"\nAnalysis complete:")
        print(f"Found {n_active} active neurons out of {n_neurons} ({100*n_active/n_neurons:.1f}%)")
        if n_active > 0:
            print(f"Average transient rate among active neurons: {np.mean(transient_rates[active_cells]):.2f} events/min")
        
        return results

    def identify_task_related_cells(self, activity_tensor: np.ndarray, 
                                  task_df: pd.DataFrame, 
                                  active_cells: np.ndarray, 
                                  fps: float = 15) -> Dict:
        """
        Identify task-related cells that show significant activity modulation during the task.
        
        Args:
            activity_tensor: Array of shape (n_trials, n_frames, n_neurons) containing dF/F traces
            task_df: DataFrame containing trial information including outcomes
            active_cells: Array of indices of active cells
            fps: Frames per second (default=15)
        
        Returns:
            dict containing:
                - task_related_cells: Boolean array indicating which cells are task-related
                - significant_periods: Dict mapping cell indices to lists of significant time periods
                - mean_traces: Array of mean activity traces for each cell
                - percentile_thresholds: 99.9th percentile threshold for each cell
                - task_related_indices: Array of indices of task-related cells
        """
        n_trials, n_frames, n_neurons = activity_tensor.shape
        
        task_related_cells = np.zeros(n_neurons, dtype=bool)
        significant_periods = {}
        mean_traces = np.zeros((n_neurons, n_frames))
        percentile_thresholds = np.zeros(n_neurons)
        
        correct_trials = task_df['outcome'] == 1
        
        for cell_idx in active_cells:
            cell_data = activity_tensor[:, :, cell_idx].flatten()
            threshold = np.percentile(cell_data, 70)
            percentile_thresholds[cell_idx] = threshold
            
            mean_trace = np.mean(activity_tensor[:, :, cell_idx], axis=0)
            mean_traces[cell_idx] = mean_trace
            
            above_threshold = mean_trace > threshold
            
            from itertools import groupby
            significant_frames = []
            for k, g in groupby(enumerate(above_threshold), lambda x: x[1]):
                if k:  # If above threshold
                    group = list(g)
                    if len(group) >= 3:  # If 3 or more consecutive frames
                        frames = [x[0] for x in group]
                        significant_frames.extend(frames)
            
            if len(significant_frames) > 0:
                task_related_cells[cell_idx] = True
                significant_periods[cell_idx] = significant_frames
        
        n_task_related = np.sum(task_related_cells)
        print(f"\nAnalysis complete:")
        print(f"Found {n_task_related} task-related neurons out of {len(active_cells)} active neurons")
        print(f"({100*n_task_related/len(active_cells):.1f}% of active neurons)")
        
        return {
            'task_related_cells': task_related_cells,
            'significant_periods': significant_periods,
            'mean_traces': mean_traces,
            'percentile_thresholds': percentile_thresholds,
            'task_related_indices': np.where(task_related_cells)[0]
        }

    def identify_selective_cells(self, activity_tensor: np.ndarray, 
                               task_df: pd.DataFrame, 
                               task_related_indices: np.ndarray, 
                               task_variable: str,
                               n_shuffles: int = 100, 
                               alpha: float = 0.05) -> Tuple[Dict, int, int]:
        """
        Identify cells that are selective for different choices using ROC analysis.
        
        Args:
            activity_tensor: Array of shape (n_trials, n_frames, n_neurons)
            task_df: DataFrame containing trial information including choices
            task_related_indices: Indices of task-related cells
            task_variable: Column name in task_df to use for selectivity analysis
            n_shuffles: Number of shuffles for null distribution (default=100)
            alpha: Significance level with Bonferroni correction (default=0.05)
        
        Returns:
            Tuple containing:
                - Dict with:
                    'selective_cells': Boolean array indicating which cells are choice-selective
                    'selectivity_index': Array of normalized selectivity indices (-1 to 1)
                    'significance_threshold': Threshold used for significance testing
                    'auc_scores': Raw AUC scores for each cell
                    'selective_indices': Indices of selective cells
                - int: Number of left-preferring cells
                - int: Number of right-preferring cells
        """
        n_trials, n_frames, _ = activity_tensor.shape
        n_cells = len(task_related_indices)
        
        selective_cells = np.zeros(n_cells, dtype=bool)
        selectivity_index = np.zeros(n_cells)
        auc_scores = np.zeros(n_cells)
        null_distributions = np.zeros((n_cells, n_shuffles))
        
        choices = task_df[task_variable].values
        mean_activity = np.mean(activity_tensor, axis=1)  # Average over time
        
        for i, cell_idx in enumerate(task_related_indices):
            cell_activity = mean_activity[:, cell_idx]
            
            auc = roc_auc_score(choices, cell_activity)
            auc_scores[i] = auc
            selectivity_index[i] = 2 * (auc - 0.5)
            
            for j in range(n_shuffles):
                shuffled_choices = np.random.permutation(choices)
                null_auc = roc_auc_score(shuffled_choices, cell_activity)
                null_distributions[i, j] = abs(2 * (null_auc - 0.5))
        
        significance_threshold = np.percentile(null_distributions, 
                                            (1 - alpha/n_cells) * 100, 
                                            axis=1)
        
        selective_cells = np.abs(selectivity_index) > significance_threshold
        
        n_selective = np.sum(selective_cells)
        print(f"\nAnalysis complete:")
        print(f"Found {n_selective} choice-selective neurons out of {n_cells} task-related neurons")
        print(f"({100*n_selective/n_cells:.1f}% of task-related neurons)")
        
        left_cells = np.sum(selectivity_index[selective_cells] < 0)
        right_cells = np.sum(selectivity_index[selective_cells] > 0)
        print(f"Left preferring: {left_cells}, Right preferring: {right_cells}")
        
        results = {
            'selective_cells': selective_cells,
            'selectivity_index': selectivity_index,
            'significance_threshold': significance_threshold,
            'auc_scores': auc_scores,
            'selective_indices': task_related_indices[selective_cells]
        }
        
        return results, left_cells, right_cells

    def identify_context_selective_cells(self,
                                  activity_tensor: np.ndarray, 
                                  task_df: pd.DataFrame, 
                                  task_related_indices: np.ndarray,
                                  n_shuffles: int = 100, 
                                  alpha: float = 0.01) -> Dict:
        """
        Identify cells that are selective for different contexts using one-way ANOVA.
        Activity is z-scored before analysis.
        
        Args:
            activity_tensor: Array of shape (n_trials, n_frames, n_neurons)
            task_df: DataFrame containing trial information including contexts
            task_related_indices: Indices of task-related cells
            n_shuffles: Number of shuffles for null distribution (default=100)
            alpha: Significance level with Bonferroni correction (default=0.01)
        
        Returns:
            dict containing:
                - selective_cells: Boolean array indicating which cells are context-selective
                - f_scores: F-statistics from ANOVA
                - p_values: P-values from ANOVA
                - preferred_context: Array indicating preferred context for each cell
                - significance_threshold: Threshold used for significance testing
                - selective_indices: Indices of selective cells
                - context_selective_indices: Dict mapping context to selective cell indices
        """
        n_trials, n_frames, _ = activity_tensor.shape
        n_cells = len(task_related_indices)
        
        # Initialize output arrays
        selective_cells = np.zeros(n_cells, dtype=bool)
        f_scores = np.zeros(n_cells)
        p_values = np.zeros(n_cells)
        preferred_context = np.zeros(n_cells, dtype=int)
        null_distributions = np.zeros((n_cells, n_shuffles))
        
        # Initialize lists to store indices for each context
        context_selective_indices = {
            0: [],  # Congruent
            1: [],  # Visual only
            2: []   # Audio only
        }
        
        # Get contexts
        contexts = task_df['context'].values
        
        # For each task-related cell
        for i, cell_idx in enumerate(task_related_indices):
            # Get cell's activity and z-score across all trials
            cell_activity = activity_tensor[:, :, cell_idx]
            mean_activity = np.mean(cell_activity)
            std_activity = np.std(cell_activity)
            
            # Take mean over time dimension
            trial_means = np.mean(cell_activity, axis=1)
            
            # Perform one-way ANOVA on z-scored data
            context_groups = [trial_means[contexts == ctx] for ctx in [0, 1, 2]]
            f_stat, p_val = stats.f_oneway(*context_groups)
            
            f_scores[i] = f_stat
            p_values[i] = p_val
            
            # Find preferred context (context with highest mean activity)
            context_means = [np.mean(group) for group in context_groups]
            preferred_context[i] = np.argmax(context_means)
            
            # Generate null distribution through shuffling
            for j in range(n_shuffles):
                shuffled_contexts = np.random.permutation(contexts)
                shuffled_groups = [trial_means[shuffled_contexts == ctx] for ctx in [0, 1, 2]]
                null_f, _ = stats.f_oneway(*shuffled_groups)
                null_distributions[i, j] = null_f
        
        # Calculate significance threshold with Bonferroni correction
        significance_threshold = np.percentile(null_distributions, 
                                             (1 - alpha/n_cells) * 100, 
                                             axis=1)
        
        # Identify selective cells
        selective_cells = f_scores > significance_threshold
        
        # Store indices for each context
        for ctx in [0, 1, 2]:
            context_mask = (preferred_context == ctx) & selective_cells
            context_selective_indices[ctx] = task_related_indices[context_mask]
        
        # Print summary
        n_selective = np.sum(selective_cells)
        print(f"\nAnalysis complete:")
        print(f"Found {n_selective} context-selective neurons out of {n_cells} task-related neurons")
        print(f"({100*n_selective/n_cells:.1f}% of task-related neurons)")
        
        # Count cells preferring each context
        for ctx in [0, 1, 2]:
            n_pref = len(context_selective_indices[ctx])
            print(f"Context {ctx} preferred by {n_pref} neurons")
        
        results = {
            'selective_cells': selective_cells,
            'f_scores': f_scores,
            'p_values': p_values,
            'preferred_context': preferred_context,
            'significance_threshold': significance_threshold,
            'selective_indices': task_related_indices[selective_cells],
            'context_selective_indices': context_selective_indices
        }
        
        return results

class avc_plotting:
    def __init__(self):
        # Define class-level constants
        self.context_names = ['Congruent', 'Visual Only', 'Audio Only']
        self.context_colors = ['purple', '#EC008C', '#27AAE1']
    
    def plot_context_accuracy(self, task_df, figsize=(3, 2), dpi=800):
        """
        Create a bar plot showing accuracy for each context.
        
        Args:
            task_df (pd.DataFrame): DataFrame containing task data with 'context' and 'outcome' columns
            figsize (tuple): Figure size in inches (default: (3, 2))
            dpi (int): Dots per inch for figure resolution (default: 800)
            
        Returns:
            tuple: (figure, axes, context_accuracy_dict)
        """
        # Calculate percentage correct for each context
        context_accuracy = {}
        for ctx in [0, 1, 2]:
            ctx_trials = task_df[task_df['context'] == ctx]
            correct_trials = ctx_trials[ctx_trials['outcome'] == 1]
            accuracy = len(correct_trials) / len(ctx_trials) * 100
            context_accuracy[ctx] = accuracy

        # Create bar plot
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        # Plot bars
        bars = ax.bar(self.context_names, 
                     [context_accuracy[i] for i in range(3)],
                     color=self.context_colors, 
                     alpha=0.8)

        # Customize plot
        ax.set_ylabel('% correct')
        ax.set_ylim(0, 100)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        ax.tick_params(axis='x', labelsize=8)

        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom')

        plt.tight_layout()
        
        return fig, ax, context_accuracy 

    def plot_selectivity_histogram(self, 
                                 results: Dict, 
                                 date: str, 
                                 labels: List[str], 
                                 figsize: Tuple[int, int] = (3, 2), 
                                 dpi: int = 400) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot histogram of selectivity indices with:
        - Blue bars for negative selective values (left-preferring)
        - Red bars for positive selective values (right-preferring)
        - Grey bars for non-selective cells
        
        Args:
            results: Results dictionary from identify_selective_cells
            date: Date of recording for title
            labels: List of two strings for negative/positive selectivity labels
            figsize: Figure size in inches (default: (3, 2))
            dpi: DPI for figure resolution (default: 400)
            
        Returns:
            tuple: (figure, axes)
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        
        # Get all selectivity indices
        all_indices = results['selectivity_index']
        selective_mask = results['selective_cells']
        
        # Create bins for all data
        bins = np.linspace(min(all_indices), max(all_indices), 20)
        
        # Plot non-selective cells in grey
        ax.hist(all_indices[~selective_mask], bins=bins, 
                color='grey', alpha=0.5, label='Non-selective')
        
        # Plot selective cells
        selective_indices = all_indices[selective_mask]
        
        # Plot negative values in blue
        ax.hist(selective_indices[selective_indices < 0], bins=bins, 
                color='blue', alpha=0.7, label=labels[0])
        
        # Plot positive values in red
        ax.hist(selective_indices[selective_indices >= 0], bins=bins, 
                color='red', alpha=0.7, label=labels[1])
        
        # Add vertical line at zero
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.5)
        
        # Customize plot
        ax.set_xlabel('Selectivity Index')
        ax.set_ylabel('Number of Cells')
        ax.set_title(f'{date}')
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add legend
        ax.legend(frameon=False, fontsize=8)
        
        plt.tight_layout()
        
        return fig, ax 

    def plot_choice_selective_neurons(self, 
                                    normalized_activity: np.ndarray,
                                    left_trials: np.ndarray,
                                    right_trials: np.ndarray,
                                    selective_neurons: np.ndarray,
                                    labels: List[str],
                                    n_neurons: int = 9,
                                    figsize: Tuple[int, int] = (8, 8),
                                    fps: float = 15) -> Tuple[plt.Figure, np.ndarray]:
        """
        Plot activity of choice-selective neurons comparing left vs right trials.
        
        Args:
            normalized_activity: Array of shape (n_trials, n_timepoints, n_neurons)
            left_trials: Boolean mask for left choice trials
            right_trials: Boolean mask for right choice trials
            selective_neurons: Array of selective neuron indices
            n_neurons: Number of neurons to plot (default: 9)
            figsize: Figure size in inches (default: (8, 8))
            fps: Frames per second (default: 15)
        
        Returns:
            tuple: (figure, array of selected neuron indices)
        """
        # Set up the plot
        fig, axs = plt.subplots(3, 3, figsize=figsize)
        plt.subplots_adjust(hspace=0.4)

        # Get random subset of selective neurons
        selected_neurons = np.random.choice(selective_neurons, 
                                          min(n_neurons, len(selective_neurons)), 
                                          replace=False)

        # Plot each neuron
        for i, ax in enumerate(axs.flat):
            if i >= len(selected_neurons):
                ax.axis('off')
                continue
            
            neuron_idx = selected_neurons[i]
            
            # Get activity for left and right trials
            left_activity = normalized_activity[left_trials, 15:, neuron_idx]
            right_activity = normalized_activity[right_trials, 15:, neuron_idx]
            
            # Calculate mean and SEM for each condition
            left_mean = gaussian_filter1d(np.mean(left_activity, axis=0), sigma=1)
            right_mean = gaussian_filter1d(np.mean(right_activity, axis=0), sigma=1)
            left_sem = stats.sem(left_activity, axis=0)
            right_sem = stats.sem(right_activity, axis=0)
            
            # Create time points array
            time_points = (np.arange(len(left_mean)) - 60) / fps
            
            # Plot mean traces
            ax.plot(time_points, left_mean, color='blue', label=labels[0], linewidth=2)
            ax.plot(time_points, right_mean, color='red', label=labels[1], linewidth=2)
            
            # Add shaded error bars
            ax.fill_between(time_points, 
                           left_mean - left_sem, 
                           left_mean + left_sem, 
                           color='blue', alpha=0.2)
            ax.fill_between(time_points, 
                           right_mean - right_sem, 
                           right_mean + right_sem, 
                           color='red', alpha=0.2)
            
            # Customize plot
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_title(f'Neuron {neuron_idx}')
            ax.vlines(x=0, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], 
                     color='black', linestyle='--', linewidth=1)
            
            if i % 3 == 0:
                ax.set_ylabel('ΔF/F(%)')
            if i >= 6:
                ax.set_xlabel('Time from ITI start (s)')
            
            ax.set_xticks(np.arange(-4, 4, 1))
            
            if i == 0:
                ax.legend(frameon=False, loc='upper left', fontsize=6)

        plt.tight_layout()
        
        return fig, selected_neurons 
    
    def plot_single_neuron_activity(self,
                                  normalized_activity: np.ndarray,
                                  left_trials: np.ndarray,
                                  right_trials: np.ndarray,
                                  neuron_idx: int,
                                  labels: List[str],
                                  figsize: Tuple[int, int] = (4, 4),
                                  fps: float = 15) -> plt.Figure:
        """
        Plot detailed activity of a single neuron comparing left vs right trials.
        
        Args:
            normalized_activity: Array of shape (n_trials, n_timepoints, n_neurons)
            left_trials: Boolean mask for left choice trials
            right_trials: Boolean mask for right choice trials
            neuron_idx: Index of neuron to plot
            figsize: Figure size in inches (default: (4, 4))
            fps: Frames per second (default: 15)
        
        Returns:
            plt.Figure: The complete figure object
        """
        # Create a figure with shared x-axis and controlled width
        fig, ((ax1, ax1_mean), (ax2, ax2_mean)) = plt.subplots(
            2, 2, 
            figsize=figsize, 
            gridspec_kw={'width_ratios': [1, 1]},
            sharex='col'
        )

        # Get activity data for left and right trials
        left_activity = normalized_activity[left_trials, 15:, neuron_idx]
        right_activity = normalized_activity[right_trials, 15:, neuron_idx]

        # Get sorting indices based on the time of maximum activity for each trial
        left_max_indices = np.argmax(left_activity, axis=1)
        right_max_indices = np.argmax(right_activity, axis=1)

        # Sort trials by their peak timing
        left_sort_idx = np.argsort(left_max_indices)[::-1]
        right_sort_idx = np.argsort(right_max_indices)[::-1]

        # Create time points in seconds (frame 60 = ITI start = 0 seconds)
        time_in_seconds = (np.arange(left_activity.shape[1]) - 60) / fps

        # Left trials heatmap (sorted)
        im1 = ax1.imshow(left_activity[left_sort_idx], 
                         extent=[time_in_seconds[0], time_in_seconds[-1], 
                                left_activity.shape[0], 0],
                         clim=(0,100), 
                         aspect='auto')
        ax1.set_title(labels[0])
        ax1.set_ylabel('Trial # (sorted)')

        # Right trials heatmap (sorted)
        im2 = ax2.imshow(right_activity[right_sort_idx], 
                         extent=[time_in_seconds[0], time_in_seconds[-1], 
                                right_activity.shape[0], 0],
                         clim=(0,100), 
                         aspect='auto')
        ax2.set_title(labels[1])
        ax2.set_xlabel('Time from ITI start(s)')
        ax2.set_ylabel('Trial # (sorted)')

        # Calculate mean and SEM
        left_mean = np.mean(left_activity, axis=0)
        right_mean = np.mean(right_activity, axis=0)
        left_sem = stats.sem(left_activity, axis=0)
        right_sem = stats.sem(right_activity, axis=0)

        # Plot mean traces with time in seconds
        ax1_mean.plot(time_in_seconds, left_mean, label='Mean', color='blue')
        ax2_mean.plot(time_in_seconds, right_mean, label='Mean', color='red')

        # Add SEM shading
        ax1_mean.fill_between(time_in_seconds, 
                             left_mean - left_sem,
                             left_mean + left_sem,
                             alpha=0.2,
                             color='blue')
        ax2_mean.fill_between(time_in_seconds,
                             right_mean - right_sem,
                             right_mean + right_sem,
                             alpha=0.2,
                             color='red')

        # Customize mean activity plots
        for ax in [ax1_mean, ax2_mean]:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_ylabel('ΔF/F(%)')
            ax.set_ylim(-5, 40)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Time from ITI start(s)')

        # Adjust layout to prevent overlap
        plt.tight_layout()
        
        return fig
    
    def plot_context_selective_examples(self,
                                  activity_tensor: np.ndarray, 
                                  task_df: pd.DataFrame, 
                                  context_results: Dict,
                                  n_examples: int = 9,
                                  figsize: Tuple[int, int] = (8, 8)) -> Tuple[plt.Figure, np.ndarray]:
        """
        Plot example context-selective neurons with z-scored traces and error shading.
        Time axis shows seconds relative to ITI start (15 frames = 1 second).
        
        Args:
            activity_tensor: Array of shape (n_trials, n_timepoints, n_neurons)
            task_df: DataFrame containing trial information including contexts
            context_results: Results dictionary from identify_context_selective_cells
            n_examples: Number of example neurons to plot (default: 9)
            figsize: Figure size in inches (default: (8, 8))
        
        Returns:
            tuple: (figure, array of selected neuron indices)
        """
        # Set up the plot
        fig, axs = plt.subplots(3, 3, figsize=figsize)
        plt.subplots_adjust(hspace=0.4)

        # Get trial indices for each context
        context_0_trials = task_df[task_df['context'] == 0].index.tolist()
        context_1_trials = task_df[task_df['context'] == 1].index.tolist()
        context_2_trials = task_df[task_df['context'] == 2].index.tolist()

        # Get random context selective neurons
        selected_neurons = np.random.choice(context_results['selective_indices'], 
                                      min(n_examples, len(context_results['selective_indices'])), 
                                      replace=False)

        # Plot each neuron
        for i, ax in enumerate(axs.flat):
            if i >= len(selected_neurons):
                ax.axis('off')
                continue
            
            neuron_idx = selected_neurons[i]
            
            # Get cell's activity and z-score across all trials
            cell_activity = activity_tensor[:, :, neuron_idx]
            mean_activity = np.mean(cell_activity)
            std_activity = np.std(cell_activity)
            z_scored_activity = (cell_activity - mean_activity) / std_activity

            # Calculate mean and SEM for each context
            for trials, color, label in zip(
                [context_0_trials, context_1_trials, context_2_trials],
                self.context_colors,
                self.context_names
            ):
                # Get activity for this context
                context_activity = cell_activity[trials]
                
                # Calculate mean and SEM
                mean_trace = gaussian_filter1d(np.mean(context_activity, axis=0), sigma=1)
                sem_trace = stats.sem(context_activity, axis=0)
                
                # Create time points array
                time_points = (np.arange(len(mean_trace)) - 60) / 15
                
                # Plot mean trace
                ax.plot(time_points, mean_trace, color=color, label=label, linewidth=2)
                
                # Add SEM shading
                ax.fill_between(time_points,
                              mean_trace - sem_trace,
                              mean_trace + sem_trace,
                              color=color,
                              alpha=0.2)
            
            # Customize plot
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_title(f'Neuron {neuron_idx}')
            ax.vlines(x=0, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], 
                     color='black', linestyle='--', linewidth=1)
            
            if i % 3 == 0:
                ax.set_ylabel('ΔF/F(%)')
            if i >= 6:
                ax.set_xlabel('Time from ITI start (s)')
            
            ax.set_xticks(np.arange(-4, 4, 1))
            
            if i == 0:
                ax.legend(frameon=False, loc='upper left', fontsize=8)

        plt.tight_layout()
        
        return fig, selected_neurons

    def plot_single_context_neuron(self,
                             activity_tensor: np.ndarray, 
                             task_df: pd.DataFrame, 
                             neuron_idx: int,
                             figsize: Tuple[int, int] = (3, 2),
                             dpi: int = 400) -> plt.Figure:
        """
        Plot a single context-selective neuron with z-scored traces and error shading.
        
        Args:
            activity_tensor: Array of shape (n_trials, n_timepoints, n_neurons)
            task_df: DataFrame containing trial information including contexts
            neuron_idx: Index of neuron to plot
            figsize: Figure size in inches (default: (3, 2))
            dpi: DPI for figure resolution (default: 400)
        
        Returns:
            plt.Figure: The complete figure object
        """
        # Create figure
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        
        # Get trial indices for each context
        context_trials = [
            task_df[task_df['context'] == ctx].index.tolist()
            for ctx in [0, 1, 2]
        ]
        
        # Get cell's activity
        cell_activity = activity_tensor[:, :, neuron_idx]
        
        # Plot each context
        for trials, color, label in zip(
            context_trials,
            self.context_colors,
            self.context_names
        ):
            # Get activity for this context
            context_activity = cell_activity[trials]
            
            # Calculate mean and SEM
            mean_trace = gaussian_filter1d(np.mean(context_activity, axis=0), sigma=1)
            sem_trace = stats.sem(context_activity, axis=0)
            
            # Create time points array
            time_points = (np.arange(len(mean_trace)) - 60) / 15
            
            # Plot mean trace
            ax.plot(time_points, mean_trace, color=color, label=label, linewidth=2)
            
            # Add SEM shading
            ax.fill_between(time_points,
                           mean_trace - sem_trace,
                           mean_trace + sem_trace,
                           color=color,
                           alpha=0.2)
        
        # Customize plot
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_title(f'Neuron {neuron_idx}')
        ax.set_xlabel('Time from ITI start (s)')
        ax.set_ylabel('ΔF/F(%)')
        ax.vlines(x=0, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], 
                 color='black', linestyle='--', linewidth=1)
        ax.set_xticks(np.arange(-4, 4, 1))
        
        plt.tight_layout()
        
        return fig