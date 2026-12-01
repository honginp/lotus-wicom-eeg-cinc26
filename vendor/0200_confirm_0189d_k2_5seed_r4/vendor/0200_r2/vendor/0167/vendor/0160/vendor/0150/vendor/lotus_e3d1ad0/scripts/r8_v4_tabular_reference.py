#!/usr/bin/env python

# Edit this script to add your team's code. Some functions are *required*, but you can edit most parts of the required functions,
# change or remove non-required functions, and add your own functions.

################################################################################
#
# Optional libraries, functions, and variables. You can change or remove them.
#
################################################################################

import joblib
import numpy as np
from scipy.signal import find_peaks
import os
import xgboost as xgb
from tqdm import tqdm

from helper_code import *
from lotus_team_helpers import *

################################################################################
# Path & Constant Configuration (Added for Robustness)
################################################################################

# Get the absolute directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Build the absolute path to the CSV file relative to the script location
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, 'channel_table.csv')

# ==========================================
# 🚨 SUBMISSION TOGGLE 🚨
# SET TO False BEFORE PUSHING TO GITHUB!
# ==========================================
DEBUG_MODE = False

################################################################################
#
# Required functions. Edit these functions to add your code, but do not change the arguments for the functions.
#
################################################################################

# Train your models. This function is *required*. You should edit this function to add your code, but do *not* change the arguments
# of this function. If you do not train one of the models, then you can return None for the model.

# Train your model.
def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):
    # Find the data files.
    if verbose:
        print('Finding the Challenge data...')

    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_metadata_list = find_patients(patient_data_file)
    num_records = len(patient_metadata_list)

    if num_records == 0:
        raise FileNotFoundError('No data were provided.')

    # Extract the features and labels from the data.
    if verbose:
        print('Extracting features and labels from the data...')

    # Iterate over the records to extract the features and labels.
    features = list()
    labels = list()
    sites = list()
    
    pbar = tqdm(range(num_records), desc="Extracting Features", unit="record", disable=not verbose)
    for i in pbar:
        if DEBUG_MODE and i >= 3 and len(set(labels)) >= 2:
            print("\n[!] DEBUG MODE ACTIVE: Fast-breaking feature extraction.")
            break
        try:
            # Extract identifiers for this specific record
            record = patient_metadata_list[i]
            patient_id = record[HEADERS['bids_folder']]
            site_id    = record[HEADERS['site_id']]
            session_id = record[HEADERS['session_id']]

            if verbose:
                pbar.set_postfix({"patient": patient_id})

            # Load the patient data.
            patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
            patient_data = load_demographics(patient_data_file, patient_id, session_id)
            demographic_features = extract_demographic_features(patient_data)

            # Load signal data.

            # Load the physiological signal.
            physiological_data_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}.edf")
            # --- Check if the file actually exists before proceeding ---
            if not os.path.exists(physiological_data_file):
                if verbose:
                    print(f"  ! Missing physiological data for {patient_id}. Skipping...")
                continue # skip record
            physiological_data, physiological_fs = load_signal_data(physiological_data_file)
            physiological_features = extract_physiological_features(physiological_data, physiological_fs, csv_path=csv_path) # This function can rename, re-reference, resample, etc. the signal data.

            # Load the algorithmic annotations.
            algorithmic_annotations_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
            algorithmic_annotations, algorithmic_fs = load_signal_data(algorithmic_annotations_file)
            algorithmic_features = extract_algorithmic_annotations_features(algorithmic_annotations)

            # Load the human annotations; these data will not be available in the hidden validation and test sets.
            human_annotations_file = os.path.join(data_folder, HUMAN_ANNOTATIONS_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}_expert_annotations.edf")
            human_annotations, human_fs = load_signal_data(human_annotations_file)
            human_features = extract_human_annotations_features(human_annotations)

            # Load the diagnoses; these data will not be available in the hidden validation and test sets.
            diagnosis_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
            label = load_diagnoses(diagnosis_file, patient_id)

            # Store the features and labels, but
            # the human annotations are not available on the hidden validation and test sets, but you
            # may want to consider how to use them for training.
            if label == 0 or label == 1:
                features.append(np.hstack([demographic_features, physiological_features, algorithmic_features]))
                labels.append(label)
                sites.append(site_id)

            if 'physiological_data' in locals(): del physiological_data
            if 'algorithmic_annotations' in locals(): del algorithmic_annotations

        except Exception as e:
            # If an error occurs (e.g., a record is corrupted), log it and move to the next
            tqdm.write(f"  !!! Error processing record {i+1} ({patient_id}): {e}")
            continue

    pbar.close()

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=int)

    # --- SAVE CACHE FOR LOCAL TUNING ---
    try:
        np.save('my_features.npy', features)
        np.save('my_labels.npy', labels)
        np.save('my_sites.npy', np.asarray(sites))
        if verbose: print("Saved features and labels to .npy files for fast tuning.")
    except Exception as e:
        pass # Ignore if writing fails in some strict environments

    # Train the models on the features.
    if verbose:
        print("Training Final XGBoost Model (Submission 5)...")
        
    model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        scale_pos_weight=2.0, 
        random_state=56,
        n_jobs=-1
    ).fit(features, labels)

    # Create a folder for the model if it does not already exist.
    os.makedirs(model_folder, exist_ok=True)

    # Save the model.
    save_model(model_folder, model)

    if verbose:
        print('Done.')
        print()

# Load your trained models. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function. If you do not train one of the models, then you can return None for the model.
def load_model(model_folder, verbose):
    model_filename = os.path.join(model_folder, 'model.sav')
    model = joblib.load(model_filename)
    return model

# Run your trained model. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function.
def run_model(model, record, data_folder, verbose):
    # Load the model.
    model = model['model']

    # Extract identifiers from the record dictionary
    patient_id = record[HEADERS['bids_folder']]
    site_id    = record[HEADERS['site_id']]
    session_id = record[HEADERS['session_id']]

    # Load the patient data.
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_data = load_demographics(patient_data_file, patient_id, session_id)
    demographic_features = extract_demographic_features(patient_data)

    # Load signal data.
    phys_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}.edf")
    if os.path.exists(phys_file):
        phys_data, phys_fs = load_signal_data(phys_file)
        # Ensure csv_path is accessible or defined
        physiological_features = extract_physiological_features(phys_data, phys_fs)
    else:
        # Fallback to zeros if file is missing (length 137)
        physiological_features = np.zeros(137)

    # Load Algorithmic Annotations
    algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id, f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
    if os.path.exists(algo_file):
        algo_data, _ = load_signal_data(algo_file)
        algorithmic_features = extract_algorithmic_annotations_features(algo_data)
    else:
        # Fallback to zeros (length 39)
        algorithmic_features = np.zeros(39)

    features = np.hstack([demographic_features, physiological_features, algorithmic_features]).reshape(1, -1)

    # Get the model outputs.
    probability_output = model.predict_proba(features)[0][1]
    binary_output = 1 if probability_output >= 0.50 else 0

    return binary_output, probability_output

################################################################################
#
# Optional functions. You can change or remove these functions and/or add new functions.
#
################################################################################

def extract_demographic_features(data):
    """
    Extracts and encodes demographic features from a metadata dictionary.
    
    Inputs:
        data (dict): A dictionary containing patient metadata (e.g., from a CSV row).
    
    Returns:
        np.array: A feature vector of length 10:
            - [0]: Age (Continuous)
            - [1:4]: Sex (One-hot: Female, Male, Other/Unknown)
            - [4:9]: Race (One-hot: Asian, Black, Other, Unavailable, White)
            - [9]: BMI (Continuous)
    """
    # 1. Age Feature (1 dimension)
    # Convert 'Age' to a float; default to 0 if missing
    age = np.array([load_age(data)])

    # 2. Sex One-Hot Encoding (3 dimensions: Female, Male, Other/Unknown)
    # Uses lowercase prefix matching to handle variants like 'F', 'Female', 'M', or 'Male'
    sex = load_sex(data)
    sex_vec = np.zeros(3)
    if sex == 'Female': 
        sex_vec[0] = 1 # Index 0: Female
    elif sex == 'Male': 
        sex_vec[1] = 1 # Index 1: Male
    else: 
        sex_vec[2] = 1 # Index 2: Other/Unknown

    # 3. Race One-Hot Encoding (5 dimensions)
    # Standardizes the raw text into one of five categories using the helper function
    race_category = get_standardized_race(data).lower()
    race_vec = np.zeros(5)
    # Pre-defined mapping for index consistency
    race_mapping = {'asian': 0, 'black': 1, 'others': 2, 'unavailable': 3, 'white': 4}
    race_vec[race_mapping.get(race_category, 2)] = 1

    # 4. Body Mass Index (BMI) Feature (1 dimension)
    # Extracts the pre-calculated mean BMI; handles strings, NaNs, and missing keys
    bmi = np.array([load_bmi(data)])

    # 5. Concatenate all components into a single vector (1 + 3 + 5 + 1 = 10)
    
    return np.concatenate([age, sex_vec, race_vec, bmi])


def extract_physiological_features(physiological_data, physiological_fs, csv_path=DEFAULT_CSV_PATH):
    """
    Standardizes channels and extracts statistical/spectral features.
    """
    original_labels = list(physiological_data.keys())

    # Step 1: Load rules and standardize names
    # Note: Use script-relative path or absolute path for robustness
    rename_rules = load_rename_rules(os.path.abspath(csv_path))
    rename_map, cols_to_drop = standardize_channel_names_rename_only(original_labels, rename_rules)

    # Step 2: Apply renaming to BOTH signals and their corresponding FS
    processed_channels = {}
    processed_fs = {}
    for old_label, data in physiological_data.items():
        if old_label in cols_to_drop:
            continue
        new_label = rename_map.get(old_label, old_label.lower())
        processed_channels[new_label] = data
        # Mapping the sampling rate to the new label
        if old_label in physiological_fs:
            processed_fs[new_label] = physiological_fs[old_label]
        else:
            # Report error and stop if no FS is found for a kept channel
            raise KeyError(f"Sampling frequency (fs) not found for channel '{old_label}' ")
        
    if 'physiological_data' in locals(): del physiological_data

    # Step 3: Construct Bipolar Derivations
    bipolar_configs = [
        ('f3-m2', 'f3', ['m2']), ('f4-m1', 'f4', ['m1']),
        ('c3-m2', 'c3', ['m2']), ('c4-m1', 'c4', ['m1']),
        ('o1-m2', 'o1', ['m2']), ('o2-m1', 'o2', ['m1']),
        ('e1-m2', 'e1', ['m2']), ('e2-m1', 'e2', ['m1']),
        ('chin1-chin2', 'chin 1', ['chin 2']),
        ('lat', 'lleg+', ['lleg-']), ('rat', 'rleg+', ['rleg-'])
    ]

    for target, pos, neg_list in bipolar_configs:
        # 1. Skip if target already exists or pos channel missing
        if target in processed_channels or pos not in processed_channels:
            continue
        
        # 2. Check all neg channels exist
        if not all(n in processed_channels for n in neg_list):
            continue

        # 3. Check sampling rate consistency
        all_involved = [pos] + neg_list
        fs_values = [processed_fs[ch] for ch in all_involved]
        
        if len(set(fs_values)) > 1:
            raise ValueError(f"Sampling rate mismatch for {target}: {dict(zip(all_involved, fs_values))}")

        # 4. Derive bipolar signal
        ref_sig = processed_channels[neg_list[0]] if len(neg_list) == 1 else tuple(processed_channels[n] for n in neg_list)
        
        derived = derive_bipolar_signal(processed_channels[pos], ref_sig)
        
        if derived is not None:
            processed_channels[target] = derived
            processed_fs[target] = processed_fs[pos]

    leads_to_check = {
        'eeg':  ['f3-m2', 'f4-m1', 'c3-m2', 'c4-m1'],
        'eog':  ['e1-m2', 'e2-m1'],
        'chin': ['chin1-chin2', 'chin'],
        'leg':  ['lat', 'rat'],
        'ecg':  ['ecg', 'ekg'],
        'resp': ['airflow', 'ptaf', 'abd', 'chest'],
        'spo2': ['spo2', 'sao2'] # Added sao2 as fallback for spo2
    }
    
    final_features = []
    for lead_type, candidates in leads_to_check.items():
        sig = None
        fs = None
        
        # Identify the first available candidate
        for candidate in candidates:
            if candidate in processed_channels and processed_channels[candidate] is not None:
                sig = processed_channels[candidate]
                fs = processed_fs.get(candidate)
                break 

        if sig is not None and len(sig) > 1 and fs is not None:
            # --- 1. Time Domain Features (7 features) ---
            std_val = np.std(sig)
            mav_val = np.mean(np.abs(sig))
            zcr = np.mean(np.diff(np.sign(sig)) != 0)
            rms = np.sqrt(np.mean(sig**2))
            activity = np.var(sig)
            
            diff_sig = np.diff(sig)
            mobility = np.sqrt(np.var(diff_sig) / activity) if activity > 0 else 0.0
            diff2_sig = np.diff(diff_sig)
            var_d1 = np.var(diff_sig)
            complexity = (np.sqrt(np.var(diff2_sig) / var_d1) / mobility) if (var_d1 > 0 and mobility > 0) else 0.0

            # --- 2. Frequency Domain Features (Absolute & Relative) ---
            n = len(sig)
            freqs = np.fft.rfftfreq(n, d=1/fs)
            fft_res = np.abs(np.fft.rfft(sig))
            psd = (fft_res**2) / (n * fs)
            
            # Define clinical EEG band masks
            delta_mask = (freqs >= 0.5) & (freqs <= 4)
            theta_mask = (freqs > 4) & (freqs <= 8)
            alpha_mask = (freqs > 8) & (freqs <= 12)
            sigma_mask = (freqs > 12) & (freqs <= 16) # Sleep spindles
            beta_mask  = (freqs > 16) & (freqs <= 30)
            
            # Calculate Absolute power in bands
            delta_p = np.trapz(psd[delta_mask], freqs[delta_mask]) if np.any(delta_mask) else 0.0
            theta_p = np.trapz(psd[theta_mask], freqs[theta_mask]) if np.any(theta_mask) else 0.0
            alpha_p = np.trapz(psd[alpha_mask], freqs[alpha_mask]) if np.any(alpha_mask) else 0.0
            sigma_p = np.trapz(psd[sigma_mask], freqs[sigma_mask]) if np.any(sigma_mask) else 0.0
            beta_p  = np.trapz(psd[beta_mask], freqs[beta_mask]) if np.any(beta_mask) else 0.0
            
            # Total Power and Ratios
            total_power = delta_p + theta_p + alpha_p + sigma_p + beta_p
            dt_ratio = delta_p / theta_p if theta_p > 0 else 0.0

            # --- NEW: RELATIVE POWER (%) ---
            if total_power > 0:
                delta_rel = delta_p / total_power
                theta_rel = theta_p / total_power
                alpha_rel = alpha_p / total_power
                sigma_rel = sigma_p / total_power
                beta_rel  = beta_p / total_power
            else:
                delta_rel = theta_rel = alpha_rel = sigma_rel = beta_rel = 0.0

            # Combine all 19 features for this lead
            final_features.extend([
                std_val, mav_val, zcr, rms, activity, mobility, complexity,
                delta_p, theta_p, alpha_p, sigma_p, beta_p, total_power, dt_ratio,
                delta_rel, theta_rel, alpha_rel, sigma_rel, beta_rel
            ])

        else:
            # Fallback: If signal is missing, pad with 19 zeros to maintain grid shape
            final_features.extend([0.0] * 19)

    # --- 3. Heart Rate Variability (HRV) from ECG ---
    ecg_sig = None
    ecg_fs = None
    # Find the ECG channel
    for ecg_name in ['ecg', 'ekg']:
        if ecg_name in processed_channels and processed_channels[ecg_name] is not None:
            ecg_sig = processed_channels[ecg_name]
            ecg_fs = processed_fs.get(ecg_name)
            break
            
    if ecg_sig is not None and len(ecg_sig) > 0 and ecg_fs is not None:
        # Find R-peaks (distance=0.4s assumes max HR of 150 bpm)
        peaks, _ = find_peaks(ecg_sig, distance=ecg_fs*0.4, prominence=np.std(ecg_sig)*0.5)
        
        if len(peaks) > 5:
            # Calculate time between peaks in milliseconds
            nn_intervals = np.diff(peaks) / ecg_fs * 1000.0  
            
            mean_hr = 60000.0 / np.mean(nn_intervals) if np.mean(nn_intervals) > 0 else 0.0
            sdnn = np.std(nn_intervals)
            rmssd = np.sqrt(np.mean(np.diff(nn_intervals)**2)) if len(nn_intervals) > 1 else 0.0
            pnn50 = np.mean(np.abs(np.diff(nn_intervals)) > 50) if len(nn_intervals) > 1 else 0.0
            
            hrv_features = [mean_hr, sdnn, rmssd, pnn50]
        else:
            hrv_features = [0.0, 0.0, 0.0, 0.0]
    else:
        hrv_features = [0.0, 0.0, 0.0, 0.0]
        
    final_features.extend(hrv_features)

    if 'processed_channels' in locals(): del processed_channels

    return np.array(final_features)

def extract_algorithmic_annotations_features(algo_data):
    """
    Upgraded: Extracts sleep architecture, fragmentation, AND Stage Transition Matrix.
    Output vector length: 39 (14 old + 25 Transition Matrix probabilities)
    """
    if not algo_data:
        return np.zeros(39)

    features = []

    # 1. Event Densities (AHI, Arousal, Limb)
    total_hours = len(algo_data.get('resp_caisr', [])) / 3600.0 if 'resp_caisr' in algo_data else 0.0
    def count_discrete_events(key):
        if key not in algo_data or total_hours <= 0: return 0.0
        sig = algo_data[key].astype(float)
        diff = np.diff((sig > 0).astype(int), prepend=0)
        return np.count_nonzero(diff == 1) / total_hours
    
    features.extend([count_discrete_events('resp_caisr'), count_discrete_events('arousal_caisr'), count_discrete_events('limb_caisr')])

    # 2. Sleep Architecture & Fragmentation
    stages = algo_data.get('stage_caisr', np.array([]))
    valid_stages = stages[stages < 9.0]
    
    if len(valid_stages) > 0:
        # Map stages strictly to indices: N3=1, N2=2, N1=3, REM=4, Wake=5 -> 0,1,2,3,4
        valid_indices = valid_stages.astype(int) - 1
        
        # Percentages
        w_pct = np.mean(valid_stages == 5)
        r_pct = np.mean(valid_stages == 4)
        n1_pct = np.mean(valid_stages == 3)
        n2_pct = np.mean(valid_stages == 2)
        n3_pct = np.mean(valid_stages == 1)
        efficiency = np.mean((valid_stages >= 1) & (valid_stages <= 4))
        
        transitions = np.count_nonzero(np.diff(valid_stages)) / total_hours if total_hours > 0 else 0.0
        
        sleep_indices = np.where((valid_stages >= 1) & (valid_stages <= 4))[0]
        if len(sleep_indices) > 0:
            first_sleep = sleep_indices[0]
            waso_minutes = np.count_nonzero(valid_stages[first_sleep:] == 5) * 0.5
        else:
            waso_minutes = 0.0
            
        # --- NEW: 5x5 TRANSITION MATRIX ---
        # How often does stage i transition to stage j?
        trans_matrix = np.zeros((5, 5))
        if len(valid_indices) > 1:
            for k in range(len(valid_indices)-1):
                from_stage = valid_indices[k]
                to_stage = valid_indices[k+1]
                if 0 <= from_stage <= 4 and 0 <= to_stage <= 4:
                    trans_matrix[from_stage, to_stage] += 1
            
            # Normalize row probabilities (so each row sums to 1.0)
            row_sums = trans_matrix.sum(axis=1, keepdims=True)
            trans_matrix = np.divide(trans_matrix, row_sums, out=np.zeros_like(trans_matrix), where=row_sums!=0)
        
        # Flatten the 5x5 matrix into 25 features
        matrix_features = trans_matrix.flatten().tolist()
            
    else:
        w_pct = n1_pct = n2_pct = n3_pct = r_pct = efficiency = transitions = waso_minutes = 0.0
        matrix_features = [0.0] * 25

    features.extend([w_pct, n1_pct, n2_pct, n3_pct, r_pct, efficiency, transitions, waso_minutes])
    
    # 3. Model Confidence
    clean_prob = lambda x: x if x < 1.0 else 0.0
    features.extend([clean_prob(np.mean(algo_data.get('caisr_prob_w', [0]))), 
                     clean_prob(np.mean(algo_data.get('caisr_prob_n3', [0]))), 
                     clean_prob(np.mean(algo_data.get('caisr_prob_arous', [0])))])

    # 4. Append Transition Matrix (Total length: 3 + 8 + 3 + 25 = 39)
    features.extend(matrix_features)

    return np.array(features)

def extract_human_annotations_features(human_data):
    """
    Extracts features from expert-scored human annotations.
    Output vector length: 12 (to match algorithmic feature length)
    """
    # If data is missing (common in hidden test sets), return a zero vector
    if not human_data or 'resp_expert' not in human_data:
        return np.zeros(12)

    features = []

    # --- 1. Human Event Indices (Events per Hour) ---
    # Total duration in hours based on 1Hz signal
    total_seconds = len(human_data.get('resp_expert', []))
    total_hours = total_seconds / 3600.0
    
    def count_discrete_events(key):
        if key not in human_data or total_hours <= 0:
            return 0.0
        sig = (human_data[key] > 0).astype(int)
        # Identify the start of each continuous event block
        diff = np.diff(sig, prepend=0)
        return np.count_nonzero(diff == 1) / total_hours

    ahi_human = count_discrete_events('resp_expert')      # Human AHI
    arousal_human = count_discrete_events('arousal_expert') # Human Arousal Index
    limb_human = count_discrete_events('limb_expert')       # Human PLMI
    
    features.extend([ahi_human, arousal_human, limb_human])

    # --- 2. Human Sleep Architecture ---
    # Standard labels: 0=W, 1=N1, 2=N2, 3=N3, 4=R, 5=Unknown/Movement
    stages = human_data.get('stage_expert', np.array([]))
    
    # Filter out label 5 (often used by experts for movement/unscored)
    valid_mask = (stages < 9.0)
    valid_stages = stages[valid_mask]
    
    if len(valid_stages) > 0:
        w_pct = np.mean(valid_stages == 5)
        r_pct = np.mean(valid_stages == 4)
        n1_pct = np.mean(valid_stages == 3)
        n2_pct = np.mean(valid_stages == 2)
        n3_pct = np.mean(valid_stages == 1)
        efficiency = np.mean(valid_stages > 0)
    else:
        w_pct = n1_pct = n2_pct = n3_pct = r_pct = efficiency = 0.0

    features.extend([w_pct, n1_pct, n2_pct, n3_pct, r_pct, efficiency])

    # --- 3. Fragmentation & Stability (Replacing Probabilities) ---
    # These metrics quantify how "broken" the sleep is, which is a key marker.
    if len(valid_stages) > 1:
        # Number of stage transitions
        transitions = np.count_nonzero(np.diff(valid_stages)) / total_hours
        # Wake After Sleep Onset (WASO) proxy: non-zero stages followed by zero
        waso_minutes = (np.count_nonzero(valid_stages == 0) * 30) / 60.0
        # REM Latency (epochs until first REM)
        rem_indices = np.where(valid_stages == 4)[0]
        rem_latency = rem_indices[0] if len(rem_indices) > 0 else 0.0
    else:
        transitions = waso_minutes = rem_latency = 0.0

    features.extend([transitions, waso_minutes, rem_latency])

    return np.array(features)


# Save your trained model.
def save_model(model_folder, model):
    d = {'model': model}
    filename = os.path.join(model_folder, 'model.sav')
    joblib.dump(d, filename)
