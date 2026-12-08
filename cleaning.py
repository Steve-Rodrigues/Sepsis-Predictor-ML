import glob #grabs each file path that matches a pattern
import os #gets the patient id from each file name

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


#vitals used across the temporal features
VITALS = ['HR', 'O2Sat', 'SBP', 'MAP', 'DBP', 'Resp', 'tempF']

#labs that get forward filled before computing the SOFA score
LAB_COLS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
            "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Glucose",
            "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
            "Hct", "Hgb", "PTT", "WBC", "Platelets"]

#columns that give away the answer, never use these as model features
LEAKY_COLS = ['SepsisLabel', 'onset', 'hours_till_onset']


# ---------------------------------------------------------------- loading / splitting

#reads every patient .psv file in a folder into one df, one row per patient-hour
def load_patient_folder(folder):
    patients = [] #stores each patient df
    for patient in glob.glob(os.path.join(folder, '*.psv')):
        df = pd.read_csv(patient, delimiter='|')
        df['patient_id'] = os.path.basename(patient)[:-4] #saves the id part of the file name as the patient id
        patients.append(df)
    return pd.concat(patients, ignore_index=True)


#loads training set A and B from the physionet download and combines them into one df
def load_raw_data(data_dir='training'):
    dfA = load_patient_folder(os.path.join(data_dir, 'training_setA'))
    dfB = load_patient_folder(os.path.join(data_dir, 'training_setB'))
    return pd.concat([dfA, dfB], ignore_index=True)


#splits by patient (keeps each patient's whole record together) and stratifies on whether the patient ever got sepsis
def split_by_patient(df, test_size=0.2, random_state=445):
    patients = df.groupby('patient_id')['SepsisLabel'].max() #1 if the patient ever got sepsis, 0 if not
    patients_train, patients_test = train_test_split(patients, test_size=test_size,
                                                     stratify=patients, random_state=random_state)
    train_df = df[df['patient_id'].isin(patients_train.index)]
    test_df = df[df['patient_id'].isin(patients_test.index)]
    return train_df, test_df


# ---------------------------------------------------------------- cleaning

#adds a Farenheit column for the temperature so it is easier to read
def add_tempF(df):
    if 'Temp' in df.columns:
        df["tempF"] = df["Temp"] * 9/5 + 32
    return df


#gets rid of impossible values (like a 400 bpm heart rate), drops the columns missing over 99% of the time,
#and sorts by patient and hour so the temporal features are in the correct order
def clean_df(df):
    df = add_tempF(df.copy()) #copy so we dont mess with the original df

    dropping = ['Bilirubin_direct', 'Fibrinogen', 'TroponinI', 'Temp']
    df = df.drop(columns=dropping, errors='ignore') #ignore errors in case those cols are not there

    #the ranges I am going to allow, anything outside is set to NaN
    feature_ranges = {'HR': (20, 300), 'O2Sat': (50, 100), 'tempF': (80, 110), 'SBP': (20, 300), 'FiO2': (0.21, 1.0)}
    for feature, (low, high) in feature_ranges.items():
        if feature in df.columns:
            df[feature] = df[feature].where(df[feature].between(low, high))
        else:
            print(f'Warning: {feature} not in the dataframe, so skipping')

    return df.sort_values(by=['patient_id', 'ICULOS'])


# ---------------------------------------------------------------- EDA helpers

#adds the onset hour (first hour a patient actually had sepsis) and the hours till onset for each row
#ONLY for EDA, these columns leak the label so they can never go into the model
def add_onset_columns(df):
    df = df.copy()
    #the label turns on 6 hours before the real onset, so the real onset is the first labeled hour + 6
    hour_diagnosed = df[df['SepsisLabel'] == 1].groupby('patient_id')['ICULOS'].min() + 6
    df['onset'] = df['patient_id'].map(hour_diagnosed) #NaN for patients who never got sepsis
    df['hours_till_onset'] = df['ICULOS'] - df['onset'] #negative before onset
    return df


# ---------------------------------------------------------------- temporal features
# every function expects the df to already be sorted by patient_id and ICULOS (clean_df does this)

#hours since each important lab was drawn, then forward fill the labs so each row holds the last measured value
def add_hours_since_lab(df):
    labs = ['Lactate', 'WBC', 'Creatinine', 'Platelets', 'Bilirubin_total', 'pH']
    for lab in labs:
        hour_helper = df['ICULOS'].where(df[lab].notna()) #holds the hour a new one is drawn
        last_hour = hour_helper.groupby(df['patient_id']).ffill() #hour of the last draw
        df[f'hours_since_{lab.lower()}'] = df['ICULOS'] - last_hour
    for lab in labs:
        df[lab] = df[lab].groupby(df['patient_id']).ffill()
    return df


#rate of lactate draws: (# draws so far) / (hours in the ICU so far)
#hours_since_lactate is 0 exactly on the hours a new lactate was drawn, so this has to run after add_hours_since_lab
def add_lactate_rate(df):
    helper_drawn = (df['hours_since_lactate'] == 0).astype(int) #1 if drawn this hour, 0 if not
    df['lactate_count'] = helper_drawn.groupby(df['patient_id']).cumsum()
    df['lactate_rate_per_hour'] = round(df['lactate_count'] / df['ICULOS'], 2) #ICULOS starts at 1 so no divide by 0
    return df


#difference between the current vital and the patient's median of that vital up to now
def add_diff_from_median(df):
    vitals = ['HR', 'tempF', 'SBP', 'Resp', 'MAP']
    vital_medians = df.groupby('patient_id')[vitals].transform(lambda patient_record: patient_record.expanding().median())
    df[vitals] = df.groupby('patient_id')[vitals].ffill() #forward fill the vitals after we got the true medians
    vital_cols = [f'diff_from_median_{v}' for v in vitals]
    df[vital_cols] = df[vitals].values - vital_medians.values
    return df


#change in the vitals over the last 5, 10, 15 hours to catch any spiking
def add_vital_changes_hours(df):
    for hr in [5, 10, 15]:
        cols = [f'diff_{v}_{hr}_hours' for v in VITALS]
        df[cols] = df.groupby('patient_id')[VITALS].diff(hr).values
    return df


#rolling min/max over the past 6 hours to see if there was an extreme vital
def add_extreme_vitals_6_hours(df):
    cols_max = ['HR_max', 'O2Sat_max', 'SBP_max', 'MAP_max', 'DBP_max', 'Resp_max', 'temp_max']
    cols_min = ['HR_min', 'O2Sat_min', 'SBP_min', 'MAP_min', 'DBP_min', 'Resp_min', 'temp_min']
    rolling = df.groupby('patient_id')[VITALS].rolling(6, min_periods=1)
    df[cols_min] = rolling.min().reset_index(level=0, drop=True).values
    df[cols_max] = rolling.max().reset_index(level=0, drop=True).values
    return df


#SOFA score: how close a patient is to organ failure at each hour
#each organ gets 0 (normal) to 4 (failure) using the WORST value over the past 24 hours
#only 4 of the 6 real SOFA organs since we dont have the brain or lung features: platelets, bilirubin, creatinine, MAP
def add_sofa_score(df):
    #forward fill the labs so we assume the last value is where the patient stands for that lab
    df[LAB_COLS] = df.groupby("patient_id")[LAB_COLS].ffill()

    max_bad = ['Bilirubin_total', 'Creatinine'] #higher is worse
    min_bad = ['Platelets', 'MAP'] #lower is worse
    results_max = df.groupby('patient_id')[max_bad].rolling(24, min_periods=1).max().reset_index(level=0, drop=True)
    results_min = df.groupby('patient_id')[min_bad].rolling(24, min_periods=1).min().reset_index(level=0, drop=True)

    # coagulation: platelets (x10^3/uL)
    platelets = results_min["Platelets"]
    plat_points = np.select([platelets < 20, platelets < 50, platelets < 100, platelets < 150], [4, 3, 2, 1], default=0)
    # liver: bilirubin (mg/dL)
    liver = results_max["Bilirubin_total"]
    liver_points = np.select([liver >= 12, liver >= 6, liver >= 2, liver >= 1.2], [4, 3, 2, 1], default=0)
    # kidneys: creatinine (mg/dL)
    kidneys = results_max["Creatinine"]
    kidney_points = np.select([kidneys >= 5, kidneys >= 3.5, kidneys >= 2, kidneys >= 1.2], [4, 3, 2, 1], default=0)
    # cardiovascular: MAP < 70 -> 1 point (vasopressor doses not available, so max is 1)
    cardio_points = np.select([results_min["MAP"] < 70], [1], default=0)

    df["sofa_score"] = plat_points + liver_points + kidney_points + cardio_points
    return df


#24 hour change in SOFA and change since admission
def add_sofa_change(df):
    df['sofa_change_24_hours'] = df.groupby('patient_id')['sofa_score'].diff(24)
    admission_sofa_scores = df.groupby('patient_id')['sofa_score'].transform('first')
    df['sofa_change_from_admission'] = df['sofa_score'] - admission_sofa_scores
    return df


#full pipeline: clean the df then add all of the temporal features
#everything is computed within each patient using only past hours, so it is safe to run on train and test separately
def transform_temporal(df):
    df = clean_df(df)
    df = add_hours_since_lab(df)
    df = add_lactate_rate(df)
    df = add_diff_from_median(df)
    df = add_vital_changes_hours(df)
    df = add_extreme_vitals_6_hours(df)
    df = add_sofa_score(df)
    df = add_sofa_change(df)
    return df


#splits a feature df into X (model features), y (labels) and groups (patient ids for grouped CV)
def get_X_y_groups(df):
    y = df['SepsisLabel']
    groups = df['patient_id']
    X = df.drop(columns=LEAKY_COLS + ['patient_id'], errors='ignore')
    return X, y, groups
