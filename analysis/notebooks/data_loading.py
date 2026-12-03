import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

class DataLoader:
    def __init__(self, base_path='/Volumes/Akhil Data/Akhil/ProcessedData'):
        """
        Initialize DataLoader with base path for data.
        
        Parameters:
        -----------
        base_path : str
            Base path to the processed data directory
        """
        self.base_path = base_path
    
    def load_behavioral_data(self, mouse_ID, date):
        """Load behavioral data for a given mouse and date."""
        save_path_df = f'{self.base_path}/{mouse_ID}/{date}/task_df_pruned.csv'
        task_df = pd.read_csv(save_path_df)
        return task_df

    def load_neuraldata_dff(self, mouse_ID, date):
        """Load dF/F neural data for a given mouse and date."""
        dff_data = np.load(f'{self.base_path}/{mouse_ID}/{date}/neural_activity_windows_dff.npz', 
                       mmap_mode='r')
        baseline_dff = dff_data['baseline']
        stimulus_dff = dff_data['stimulus']
        choice_dff = dff_data['choice']
        iti_dff = dff_data['iti']
        
        return baseline_dff, stimulus_dff, choice_dff, iti_dff

    def load_neuraldata_deconv(self, mouse_ID, date):
        """Load deconvolved neural data for a given mouse and date."""
        deconv_data = np.load(f'{self.base_path}/{mouse_ID}/{date}/neural_activity_windows_deconv.npz',
                              mmap_mode='r')
        baseline_deconv = deconv_data['baseline']
        stimulus_deconv = deconv_data['stimulus']
        choice_deconv = deconv_data['choice']
        iti_deconv = deconv_data['iti']
        
        return baseline_deconv, stimulus_deconv, choice_deconv, iti_deconv
    
    def load_movement_data(self, mouse_ID, date):
        """Load movement data for a given mouse and date."""
        movement_data = np.load(f'{self.base_path}/{mouse_ID}/{date}/movement_windows.npz',
                                mmap_mode='r')
        baseline_movement = movement_data['baseline']
        stimulus_movement = movement_data['stimulus']
        choice_movement = movement_data['choice']
        iti_movement = movement_data['iti']
        
        return baseline_movement, stimulus_movement, choice_movement, iti_movement

    def load_data_dff_only(self, mouse_ID, date):
        """Load and concatenate dF/F data only."""
        baseline_dff, stimulus_dff, choice_dff, iti_dff = self.load_neuraldata_dff(mouse_ID, date)
        dff_data_concatenated = np.concatenate([baseline_dff, stimulus_dff, choice_dff, iti_dff], axis=1)
        return dff_data_concatenated

    def load_data_deconv_only(self, mouse_ID, date):
        """Load and concatenate deconvolved data only."""
        baseline_deconv, stimulus_deconv, choice_deconv, iti_deconv = self.load_neuraldata_deconv(mouse_ID, date)
        deconv_data_concatenated = np.concatenate([baseline_deconv, stimulus_deconv, choice_deconv, iti_deconv], axis=1)
        return deconv_data_concatenated

    def load_movement_data_only(self, mouse_ID, date):
        """Load movement data only."""
        baseline_movement, stimulus_movement, choice_movement, iti_movement = self.load_movement_data(mouse_ID, date)
        movement_data_concatenated = np.concatenate([baseline_movement, stimulus_movement, choice_movement, iti_movement], axis=2)
        return movement_data_concatenated

    def load_data(self, mouse_ID, date):
        """Load all data types for a given mouse and date."""
        task_df = self.load_behavioral_data(mouse_ID, date)
        baseline_dff, stimulus_dff, choice_dff, iti_dff = self.load_neuraldata_dff(mouse_ID, date)
        dff_data_concatenated = np.concatenate([baseline_dff, stimulus_dff, choice_dff, iti_dff], axis=1)
        baseline_deconv, stimulus_deconv, choice_deconv, iti_deconv = self.load_neuraldata_deconv(mouse_ID, date)
        deconv_data_concatenated = np.concatenate([baseline_deconv, stimulus_deconv, choice_deconv, iti_deconv], axis=1)
        baseline_movement, stimulus_movement, choice_movement, iti_movement = self.load_movement_data(mouse_ID, date)
        return task_df, dff_data_concatenated, deconv_data_concatenated, baseline_movement

    @staticmethod
    def normalize_activity_previous_trial(all_activity):
        """
        Normalize neural activity using the previous trial's last 15 frames as baseline.
        
        Parameters:
        -----------
        all_activity : np.ndarray
            Neural activity data with shape (n_trials, n_frames, n_neurons)
            
        Returns:
        --------
        normalized_activity : np.ndarray
            Normalized neural activity as percent change from baseline
        """
        n_trials, n_frames, n_neurons = all_activity.shape
        normalized_activity = np.zeros_like(all_activity)
        
        # Handle first trial using its own first 15 frames as baseline
        first_trial_baseline = all_activity[0, 0:15, :].mean(axis=0)
        normalized_activity[0] = (all_activity[0] - first_trial_baseline[None, :]) * 100
        
        # For remaining trials, use previous trial's last 15 frames
        prev_trial_baselines = all_activity[:-1, -15:, :].mean(axis=1)
        normalized_activity[1:] = (all_activity[1:] - prev_trial_baselines[:, None, :]) * 100
        
        # Apply Gaussian smoothing to each neuron
        for neuron_idx in range(n_neurons):
            normalized_activity[..., neuron_idx] = gaussian_filter1d(
                normalized_activity[..., neuron_idx], 
                sigma=0.8,
                axis=1
            )
        
        return normalized_activity

    def create_session_data_list(self, mouse_sessions):
        """
        Create a list of session data dictionaries from multiple mice and sessions.
        
        Parameters:
        -----------
        mouse_sessions : dict
            Dictionary mapping mouse IDs to their session dates
            
        Returns:
        --------
        session_data_list : list of dicts
            List where each dict contains task_df, neural_data, and session info
        """
        session_data_list = []
        total_sessions = sum(len(dates) for dates in mouse_sessions.values())
        processed_sessions = 0
        
        for mouse_ID, session_dates in mouse_sessions.items():
            print(f"\nProcessing mouse: {mouse_ID}")
            
            for date in session_dates:
                try:
                    # Load data
                    task_df = self.load_behavioral_data(mouse_ID, date)
                    dff_data = self.load_data_dff_only(mouse_ID, date)
                    deconv_data = self.load_data_deconv_only(mouse_ID, date)
                    normalized_activity = self.normalize_activity_previous_trial(dff_data)
                    movement_data = self.load_movement_data_only(mouse_ID, date)
                    # Create session dictionary
                    session_dict = {
                        'task_df': task_df,
                        'dff_data': dff_data,
                        'deconv_data': deconv_data,
                        'normalized_activity': normalized_activity,
                        'movement_data': movement_data,
                        'session_id': f"{mouse_ID}_{date}",
                        'mouse_id': mouse_ID,
                        'date': date,
                        'movement_data': movement_data
                    }
                    
                    # Print session info
                    print(f"\nSession {mouse_ID}_{date}:")
                    print(f"Number of trials: {len(task_df)}")
                    print(f"Number of neurons: {dff_data.shape[2]}")
                    print(f"Trials per context:")
                    for context, name in {0: 'Congruent', 1: 'Visual', 2: 'Audio'}.items():
                        n_trials = len(task_df[task_df['context'] == context])
                        print(f"  {name}: {n_trials}")
                    
                    session_data_list.append(session_dict)
                    processed_sessions += 1
                    
                except Exception as e:
                    print(f"\nError processing session {mouse_ID}_{date}: {str(e)}")
                    continue
        
        print(f"\nSuccessfully loaded {processed_sessions} out of {total_sessions} total sessions")
        
        # Print summary per mouse
        print("\nSummary by mouse:")
        for mouse_ID in mouse_sessions:
            mouse_sessions_loaded = sum(1 for s in session_data_list if s['mouse_id'] == mouse_ID)
            total_mouse_sessions = len(mouse_sessions[mouse_ID])
            print(f"{mouse_ID}: {mouse_sessions_loaded}/{total_mouse_sessions} sessions loaded")
        
        return session_data_list
