import numpy as np
import os 
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import scipy.io
from scipy.io import loadmat
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler
import warnings
from scipy import stats
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ranksums
from scipy.signal import find_peaks
from numba import jit, prange
import matplotlib as mpl
import random
import pickle
import gzip
from pathlib import Path
from oasis.functions import gen_data, gen_sinusoidal_data, deconvolve, estimate_parameters
from oasis.plotting import simpleaxis
from oasis.oasis_methods import oasisAR1, oasisAR2
import hdf5storage
from neo.io import AxonIO
from typing import Dict, List, Tuple, Any
from concurrent.futures import ThreadPoolExecutor

class data_processing_mat:
    """
    A class for processing and analyzing neural imaging data from behavioral experiments.
    
    This class provides methods for converting .mat files to Python dictionaries,
    saving/loading data, and organizing behavioral data into pandas DataFrames.
    """

    # Class-level mapping dictionaries
    visual_stim_maps = {
        'psych': {
            1: 0, 2: 15, 3: 25, 4: 65, 5: 75, 6: 90,
            7: 0, 8: 15, 9: 25, 10: 65, 11: 75, 12: 90,
            13: 0, 14: 15, 15: 25, 16: 65, 17: 75, 18: 90
        },
        '2loc': {
            1: 0, 2: 90, 3: 0, 4: 90, 5: 90, 6: 0
        },
        'aud': {
            1: np.nan, 2: np.nan
        }
    }
    
    audio_stim_maps = {
        'psych': {
            1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1,
            7: 1, 8: 1, 9: 1, 10: 0, 11: 0, 12: 0,
            13: 1, 14: 1, 15: 1, 16: 0, 17: 0, 18: 0
        },
        '2loc': {
            1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 1
        },
        'aud': {
            1: 0, 2: 1
        }
    }
    
    context_maps = {
        'psych': {
            1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0,
            7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 1,
            13: 2, 14: 2, 15: 2, 16: 2, 17: 2, 18: 2
        },
        '2loc': {
            1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2
        },
        'aud': {
            1: 2, 2: 2
        }
    }

    def __init__(self):
        pass
        
    def convert_imaging_mat_to_dict(self, path, file_name):
        """
        Convert a MATLAB imaging file to a Python dictionary format.
        
        Args:
            path (str): Path to the directory containing the imaging.mat file
            
        Returns:
            tuple: (data_dict, imaged_trials)
                - data_dict (dict): Dictionary containing processed imaging data
                - imaged_trials (list): List of trial indices that were imaged
        """
        with h5py.File(os.path.join(path, '{}.mat'.format(file_name)), 'r', libver='latest', swmr=True) as f:
            # Get all required data paths upfront to avoid repeated dictionary access
            imaging = f['imaging']
            frame_id = imaging['frame_id']
            start_it = imaging['start_it']
            
            # More efficient trial info collection using numpy operations
            trial_info = np.array([
                np.array(f[frame_id[trial][0]])[0][0] if np.array(f[frame_id[trial][0]])[0] > 0 
                else 0 for trial in range(start_it.shape[0])
            ])
            
            imaged_trials = np.where(trial_info > 1)[0]
            
            # Pre-fetch all data sources
            movement_data = imaging['movement_in_imaging_time']
            behav_data = imaging['virmen_trial_info']
            deconv_data = imaging['deconv']
            dff_data = imaging['dff']
            z_scored_dff_data = imaging['z_dff']
            
            # Define features
            mov_features = ['y_position', 'x_position', 'is_reward', 'in_ITI', 'pure_tones', 
                           'maze_frames', 'iti_frames', 'reward_frames', 'turn_frame']
            behav_features = ['correct', 'left_turn', 'condition']
            
            # Process trials
            data_dict = {}
            for trial in imaged_trials:
                mov_info = f[movement_data[trial][0]]
                behav_info = f[behav_data[trial][0]]
                
                trial_dict = {
                    # Movement features
                    feature: np.array(mov_info[feature], dtype=int).ravel()
                    for feature in mov_features
                }
                
                # Behavior features
                trial_dict.update({
                    feature: int(np.array(behav_info[feature]).ravel()[0])
                    for feature in behav_features
                })
                
                # Neural data
                trial_dict.update({
                    'deconv_data': np.array(f[deconv_data[trial][0]]),
                    'dff_data': np.array(f[dff_data[trial][0]]),
                    'z_dff_data': np.array(f[z_scored_dff_data[trial][0]])
                })
                
                data_dict[trial + 1] = trial_dict
                
            return data_dict, imaged_trials.tolist()
    
    def save_data_dict_as_pickle(self, data_dict, path, mouse_ID, date):
        """
        Save a data dictionary as a compressed pickle file.
        
        Args:
            data_dict (dict): Dictionary containing processed data
            path (str): Directory path where the pickle file will be saved
            mouse_ID (str): Identifier for the mouse
            date (str): Date of the experiment
            
        Returns:
            None
        """
        filepath = os.path.join(path, f"{mouse_ID}_{date}.pickle")
        with gzip.open(filepath, "wb") as file:
            pickle.dump(data_dict, file)
            
    def load_saved_pickle_dict(self, path, mouse_ID, date):
        """
        Load a previously saved compressed pickle file containing processed data.
        
        Args:
            path (str): Directory path where the pickle file is located
            mouse_ID (str): Identifier for the mouse
            date (str): Date of the experiment
            
        Returns:
            dict: Loaded data dictionary
        """
        filepath = os.path.join(path, f"{mouse_ID}_{date}.pickle")
        with gzip.open(filepath, "rb") as file:
            data_dict = pickle.load(file)
        return data_dict

    def convert_array_choice(self, arr):
        """
        Convert choice array to standardized format where 0=Left and 1=Right.
        
        Args:
            arr (numpy.ndarray): Array of choices where 1=Left and 0=Right
            
        Returns:
            list: Converted choices where 0=Left and 1=Right
        """
        return [1 - x for x in arr]
    
    def organize_behavioral_data_into_df(self, data_dict, tasktype='aud'):
        """
        Organize behavioral data into a pandas DataFrame with trial information and event frames.
        
        Args:
            data_dict (dict): Dictionary containing trial data
            tasktype (str): Type of task ('aud', '2loc', or 'psych')
            
        Returns:
            pandas.DataFrame: Organized behavioral data with the following columns:
                - Trial: Trial number
                - trial_type: Type of trial
                - choice: Animal's choice (0=Left, 1=Right)
                - outcome: Trial outcome (0=Incorrect, 1=Correct)
                - Visual_Stim: Visual stimulus value
                - Audio_Stim: Audio stimulus value
                - context: Context value
                - sound onset: Frame when sound starts
                - turn frame: Frame when animal turns
                - iti start: Frame when inter-trial interval starts
                - trial length: Total length of trial in frames
                
        Raises:
            ValueError: If tasktype is not one of 'aud', '2loc', or 'psych'
        """
        if tasktype not in ['aud', '2loc', 'psych']:
            raise ValueError("tasktype must be one of: 'aud', '2loc', 'psych'")

        # Extract trial information
        Conditions = []
        Choices = []
        Outcomes = []
        for trial in data_dict.keys():
            condition = data_dict[trial]['condition']
            choice = data_dict[trial]['left_turn']
            outcome = data_dict[trial]['correct']
            Conditions.append(condition)
            Choices.append(choice)
            Outcomes.append(outcome)

        Conditions = np.array(Conditions)
        Choices = np.array(Choices)
        Outcomes = np.array(Outcomes)

        choice = self.convert_array_choice(Choices)

        # Create initial DataFrame
        task_data = {    
            'Trial': data_dict.keys(),
            'trial_type': Conditions,
            'choice': choice,
            'outcome': Outcomes
        }

        task_df = pd.DataFrame(task_data)

        # Apply mappings based on tasktype
        task_df['Visual_Stim'] = task_df['trial_type'].map(self.visual_stim_maps[tasktype])
        task_df['Audio_Stim'] = task_df['trial_type'].map(self.audio_stim_maps[tasktype])
        task_df['context'] = task_df['trial_type'].map(self.context_maps[tasktype])

        # Add event frames
        task_df = self.task_event_frames(data_dict, task_df)

        # Calculate ITI start frames based on task type
        Iti_start = []
        for trial in task_df.index:
            if tasktype == 'aud':
                if task_df['outcome'][trial] == 0:
                    iti_start = task_df['trial length'][trial] - 75
                else:
                    iti_start = task_df['trial length'][trial] - 45
            else:  # Add specific ITI calculations for other task types if needed
                if task_df['outcome'][trial] == 0:
                    iti_start = task_df['trial length'][trial] - 75
                else:
                    iti_start = task_df['trial length'][trial] - 45
            Iti_start.append(iti_start)
        
        task_df['iti start'] = Iti_start

        # Reorder columns
        task_df = task_df[[
            'Trial',
            'trial_type',
            'choice',
            'outcome',
            'Visual_Stim',
            'Audio_Stim',
            'context',
            'sound onset',
            'turn frame',
            'iti start',
            'trial length'
        ]]

        return task_df
    
    def organize_behavioral_data_into_df_new(self, data_dict, imaged_trials, tasktype='psych'):
        """
        Organize behavioral data into a pandas DataFrame.
        """
        if tasktype not in ['aud', '2loc', 'psych']:
            raise ValueError("tasktype must be one of: 'aud', '2loc', 'psych'")

        trial_data = []
        
        for trial_num in imaged_trials:
            trial_info = data_dict[trial_num]
            
            # Get trial length from neural data
            trial_length = len(trial_info['dff']) if 'dff' in trial_info else len(trial_info['deconv'])
            
            trial_data.append({
                'trial_num': trial_num,
                'condition': trial_info['condition'],  # These are now directly in trial_info
                'choice': trial_info['left_turn'],
                'outcome': trial_info['correct'],
                'trial_length': trial_length
            })

        # Create DataFrame
        task_df = pd.DataFrame({
            'Trial': [t['trial_num'] for t in trial_data],
            'trial_type': [t['condition'] for t in trial_data],
            'choice': [t['choice'] for t in trial_data],
            'outcome': [t['outcome'] for t in trial_data],
            'trial length': [t['trial_length'] for t in trial_data]
        })

        # Map the stimuli and context using the condition numbers
        task_df['Visual_Stim'] = task_df['trial_type'].map(self.visual_stim_maps[tasktype])
        task_df['Audio_Stim'] = task_df['trial_type'].map(self.audio_stim_maps[tasktype])
        task_df['context'] = task_df['trial_type'].map(self.context_maps[tasktype])
        
        # Add default values for sound onset and turn frame
        task_df['sound onset'] = 30  # typical value, adjust if needed
        task_df['turn frame'] = task_df['trial length'] - 45  # typical value, adjust if needed
        
        # Calculate ITI start
        task_df['iti start'] = task_df.apply(
            lambda row: max(0, int(row['trial length'] - (75 if row['outcome'] == 0 else 45))),
            axis=1
        )

        # Reorder columns
        return task_df[[
            'Trial', 'trial_type', 'choice', 'outcome',
            'Visual_Stim', 'Audio_Stim', 'context',
            'sound onset', 'turn frame', 'iti start', 'trial length'
        ]]

    def task_event_frames(self, data_dict, task_df):
        """
        Extract and add event frame information to the task DataFrame.
        
        Args:
            data_dict (dict): Dictionary containing trial data
            task_df (pandas.DataFrame): DataFrame to add event frames to
            
        Returns:
            pandas.DataFrame: Task DataFrame with added columns:
                - sound onset: Frame when sound starts
                - turn frame: Frame when animal turns
                - trial length: Total length of trial in frames
        """
        sound_onset = []
        turn_frame = []
        iti_start = []
        trial_length = []
        
        for trial in data_dict.keys(): 
            y_pos = data_dict[trial]['y_position'] 
            sound_onset_frame = np.where(y_pos > 50)[0][0]
            turn = data_dict[trial]['turn_frame'][0]
            iti = data_dict[trial]['iti_frames']
            
            sound_onset.append(sound_onset_frame)
            turn_frame.append(turn)
            iti_start.append(iti[0])
            trial_length.append(len(y_pos))
            
        task_df['sound onset'] = sound_onset
        task_df['turn frame'] = turn_frame
        #task_df['iti start'] = iti_start  # Commented out as in original
        task_df['trial length'] = trial_length

        return task_df
    
    def neural_data_extraction(self, data_dict):
        """
        Extract and threshold neural data from trials.
        
        Args:
            data_dict (dict): Dictionary containing trial data
            
        Returns:
            list: List of neural activity matrices for each trial,
                 where each matrix has shape (neurons x frames)
                 Values below 0.05 are set to 0
        """
        trial_data = []  # shape = trials x neurons x frames 
        for trial in data_dict.keys(): 
            neural_data = data_dict[trial]['deconv_data'].T  # shape = neurons x frames 
            neural_data[neural_data[:,:] < 0.05] = 0 
            trial_data.append(neural_data)
        return trial_data

class data_processing_py:
    """
    A class to handle processing of deconvolution alignment data.
    
    Contains methods for loading imaging data, organizing behavioral data,
    and extracting neural data.
    """
    
    def __init__(self):
        # Class-level mapping dictionaries
        self.visual_stim_maps = {
            'psych': {
                1: 0, 2: 15, 3: 25, 4: 65, 5: 75, 6: 90,
                7: 0, 8: 15, 9: 25, 10: 65, 11: 75, 12: 90,
                13: 0, 14: 15, 15: 25, 16: 65, 17: 75, 18: 90
            },
            '2loc': {
                1: 0, 2: 90, 3: 0, 4: 90, 5: 90, 6: 0
            },
            'aud': {
                1: np.nan, 2: np.nan
            }
        }
        
        self.audio_stim_maps = {
            'psych': {
                1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1,
                7: 1, 8: 1, 9: 1, 10: 0, 11: 0, 12: 0,
                13: 1, 14: 1, 15: 1, 16: 0, 17: 0, 18: 0
            },
            '2loc': {
                1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 1
            },
            'aud': {
                1: 0, 2: 1
            }
        }
        
        self.context_maps = {
            'psych': {
                1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0,
                7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 1,
                13: 2, 14: 2, 15: 2, 16: 2, 17: 2, 18: 2
            },
            '2loc': {
                1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2
            },
            'aud': {
                1: 2, 2: 2
            }
        }

    @staticmethod
    def load_imaging_data(load_path: str) -> Tuple[Dict, List]:
        """
        Load the imaging dictionary and list of imaged trials.
        
        Args:
            load_path (str): Path where the files are saved
            
        Returns:
            tuple: (imaging_dict, imaged_trials)
                - imaging_dict (dict): Dictionary containing all trial data
                - imaged_trials (list): List of trial numbers that have imaging data
        """
        with open(f'{load_path}/imaging_data.pkl', 'rb') as f:
            imaging_dict = pickle.load(f)
        
        with open(f'{load_path}/imaged_trials.pkl', 'rb') as f:
            imaged_trials = pickle.load(f)
        
        return imaging_dict, imaged_trials
    
    def load_file(self, filepath: str) -> object:
        """
        Helper function to load a single file using memory mapping when possible.
        
        Args:
            filepath (str): Path to the file to load
            
        Returns:
            object: Loaded data
            
        Notes:
            - Uses memory mapping for large files to reduce memory usage
            - Supports both compressed (.gz) and uncompressed pickle files
            - Automatically falls back to regular loading if memory mapping fails
        """
        try:
            if filepath.endswith('.gz'):
                # For compressed files, use a buffered approach
                with gzip.open(filepath, 'rb') as f:
                    return pickle.load(f)
            else:
                # For uncompressed files, try memory mapping first
                import mmap
                with open(filepath, 'rb') as f:
                    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                    return pickle.load(mm)
        except Exception as e:
            # Fall back to regular loading if memory mapping fails
            print(f"Warning: Memory mapping failed, falling back to regular loading: {str(e)}")
            with open(filepath, 'rb') as f:
                return pickle.load(f)

    def load_imaging_data_fast(self, load_path: str, chunk_size: int = 1024*1024) -> Tuple[Dict, List]:
        """
        Load the imaging dictionary and list of imaged trials using optimized parallel processing.
        
        Args:
            load_path (str): Path where the files are saved
            chunk_size (int): Size of chunks for reading large files (default: 1MB)
                
        Returns:
            tuple: (imaging_dict, imaged_trials)
                - imaging_dict (dict): Dictionary containing all trial data
                - imaged_trials (list): List of trial numbers that have imaging data
                
        Notes:
            - Uses parallel processing with ThreadPoolExecutor
            - Implements memory mapping for large files
            - Supports both compressed and uncompressed files
            - Includes progress tracking and timeout handling
        """
        # Define file paths
        imaging_path = os.path.join(load_path, 'imaging_data.pkl')
        trials_path = os.path.join(load_path, 'imaged_trials.pkl')
        
        # Configure loading parameters
        max_workers = min(2, os.cpu_count() or 1)  # Use at most 2 workers
        timeout = 60  # 60 second timeout
        
        # Load files in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit loading tasks
            future_imaging = executor.submit(self.load_file, imaging_path)
            future_trials = executor.submit(self.load_file, trials_path)
            
            try:
                # Wait for both files to load with timeout
                imaging_dict = future_imaging.result(timeout=timeout)
                imaged_trials = future_trials.result(timeout=timeout)
                
            except TimeoutError:
                raise TimeoutError(f"Loading took longer than {timeout} seconds")
            except Exception as e:
                raise RuntimeError(f"Failed to load imaging data: {str(e)}")
            
        return imaging_dict, imaged_trials

    @staticmethod
    def convert_array_choice(arr: np.ndarray) -> List:
        """
        Convert choice array to standardized format where 0=Left and 1=Right.
        
        Args:
            arr (numpy.ndarray): Array of choices where 1=Left and 0=Right
            
        Returns:
            list: Converted choices where 0=Left and 1=Right
        """
        return [1 - x for x in arr]

    def organize_behavioral_data_into_df_new(self, data_dict: Dict, imaged_trials: List, tasktype: str = 'aud') -> pd.DataFrame:
        """
        Organize behavioral data into a pandas DataFrame.
        
        Args:
            data_dict (dict): Dictionary containing trial data
            imaged_trials (list): List of trial numbers
            tasktype (str): Type of task ('aud', '2loc', or 'psych')
            
        Returns:
            pd.DataFrame: Organized behavioral data
        """
        if tasktype not in ['aud', '2loc', 'psych']:
            raise ValueError("tasktype must be one of: 'aud', '2loc', 'psych'")

        trial_keys = [t for t in imaged_trials]
        trial_data = []
        
        for trial_key in trial_keys:
            trial_info = data_dict[trial_key].get('virmen_trial_info', {})
            trial_data.append({
                'trial_num': trial_key,
                'condition': trial_info.get('condition', 0),
                'choice': trial_info.get('left_turn', 0),
                'outcome': trial_info.get('correct', 0),
                'movement_data': data_dict[trial_key].get('movement_in_imaging_time', {})
            })

        task_df = pd.DataFrame({
            'Trial': [t['trial_num'] for t in trial_data],
            'trial_type': [t['condition'] for t in trial_data],
            'choice': self.convert_array_choice([t['choice'] for t in trial_data]),
            'outcome': [t['outcome'] for t in trial_data]
        })

        task_df['Visual_Stim'] = task_df['trial_type'].map(self.visual_stim_maps[tasktype])
        task_df['Audio_Stim'] = task_df['trial_type'].map(self.audio_stim_maps[tasktype])
        task_df['context'] = task_df['trial_type'].map(self.context_maps[tasktype])

        movement_data = self._process_movement_data(trial_data)
        
        task_df['sound onset'] = [m['sound_onset'] for m in movement_data]
        task_df['turn frame'] = [m['turn_frame'] for m in movement_data]
        task_df['trial length'] = [m['trial_length'] for m in movement_data]
        
        task_df['iti start'] = task_df.apply(
            lambda row: int(row['trial length'] - (75 if row['outcome'] == 0 else 45)),
            axis=1
        )

        return task_df[[
            'Trial', 'trial_type', 'choice', 'outcome',
            'Visual_Stim', 'Audio_Stim', 'context',
            'sound onset', 'turn frame', 'iti start', 'trial length'
        ]]

    @staticmethod
    def _process_movement_data(trial_data: List) -> List:
        """
        Process movement data from trial data.
        
        Args:
            trial_data (list): List of trial data dictionaries
            
        Returns:
            list: Processed movement data
        """
        movement_data = []
        for t in trial_data:
            mov_data = t['movement_data']
            if not mov_data:
                movement_data.append({
                    'sound_onset': 0,
                    'turn_frame': 0,
                    'trial_length': 0
                })
                continue
                
            y_pos = mov_data.get('y_position', [])
            x_pos = mov_data.get('x_position', [])
            
            movement_data.append({
                'sound_onset': np.where(y_pos > 50)[0][0] if len(y_pos) and any(y_pos > 50) else 0,
                'turn_frame': np.where(np.abs(x_pos) > 0.1)[0][0] if len(x_pos) and any(np.abs(x_pos) > 0.1) else (len(y_pos)-1 if len(y_pos) else 0),
                'trial_length': len(y_pos)
            })
        return movement_data

    @staticmethod
    def neural_data_extraction(data_dict: Dict, imaged_trials: List) -> List:
        """
        Extract and threshold neural data from trials.
        
        Args:
            data_dict (dict): Dictionary containing trial data
            imaged_trials (list): List of trial numbers
            
        Returns:
            list: List of neural activity matrices for each trial,
                    where each matrix has shape (neurons x frames)
                    Values below 0.05 are set to 0
        """
        trial_keys = [t for t in imaged_trials]
        trial_data_dff = []
        trial_data_deconv = []
        for trial in trial_keys:
            # Extract both deconv and dff data
            neural_data_deconv = data_dict[trial]['deconv'].T
            neural_data_dff = data_dict[trial]['dff'].T

            # Apply threshold only to deconvolved data
            neural_data_deconv[neural_data_deconv[:,:] < 0.05] = 0

            # Store both types
            trial_data_deconv.append(neural_data_deconv)
            trial_data_dff.append(neural_data_dff)
        return trial_data_dff, trial_data_deconv
    

