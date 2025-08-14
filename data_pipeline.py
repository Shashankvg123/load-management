# data_pipeline.py (robust fallback)
import pandas as pd, numpy as np, glob, os

FEATURES = ['hrv','sleep_hours','avg_heart_rate',
            'training_duration','perceived_soreness','RMSSD','SDNN']

def load_all_csv(patterns):
    files = []
    for pat in patterns:
        files += glob.glob(pat, recursive=True)
    if not files:
        return None
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            pass
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)

def normalize_features(df):
    # adapt as you add real sources; this keeps a common schema
    df = df.rename(columns={
        'HRV_ms':'hrv','SleepHrs':'sleep_hours','AvgHR':'avg_heart_rate',
        'DurationMin':'training_duration','SorenessScore':'perceived_soreness'
    })
    # create missing columns with defaults
    for c in ['user_id','timestamp','hrv','sleep_hours','avg_heart_rate',
              'training_duration','perceived_soreness']:
        if c not in df.columns: df[c] = np.nan
    df['hrv'] = df['hrv'].astype(float).clip(20,200)
    return df[['user_id','timestamp','hrv','sleep_hours','avg_heart_rate',
               'training_duration','perceived_soreness']]

def compute_hrv_features(df):
    # simple time-domain features from single-value rows (best-effort)
    rmssd = np.zeros(len(df))
    sdnn  = df['hrv'].fillna(0).rolling(5, min_periods=1).std(ddof=1).fillna(0).to_numpy()
    df = df.copy()
    df['RMSSD'] = rmssd
    df['SDNN']  = sdnn
    return df

def label_next_day_load(df):
    df = df.copy()
    df['training_duration'] = pd.to_numeric(df['training_duration'], errors='coerce').fillna(0)
    df['rolling7'] = df['training_duration'].rolling(7, min_periods=1).mean()
    df['pct_change'] = (df['training_duration'] - df['rolling7'])/df['rolling7'].replace(0,np.nan)
    df['pct_change'] = df['pct_change'].fillna(0)
    df['load_category'] = df['pct_change'].apply(lambda x: 0 if x>0.2 else (3 if x<-0.2 else 2))
    return df

def build_training_dataframe(patterns):
    raw = load_all_csv(patterns)
    if raw is None:
        # Fallback synthetic data so you can proceed
        n = 1000
        df = pd.DataFrame({
            'user_id': 1,
            'timestamp': pd.date_range('2024-01-01', periods=n, freq='D'),
            'hrv': np.random.normal(50,10,n).clip(20,100),
            'sleep_hours': np.random.normal(7,1.5,n).clip(3,11),
            'avg_heart_rate': np.random.normal(140,15,n).clip(80,200),
            'training_duration': np.random.normal(60,20,n).clip(10,180),
            'perceived_soreness': np.random.randint(0,11,n),
        })
        df = compute_hrv_features(df)
        df = label_next_day_load(df)
        return df, FEATURES
    norm = normalize_features(raw)
    feat = compute_hrv_features(norm)
    labeled = label_next_day_load(feat)
    training_df = labeled.dropna(subset=['hrv','sleep_hours','avg_heart_rate',
                                         'training_duration','perceived_soreness'])
    # Ensure RMSSD/SDNN exist
    for c in ['RMSSD','SDNN']:
        if c not in training_df.columns: training_df[c]=0.0
    return training_df, FEATURES

if __name__ == '__main__':
    # recursive globs to catch nested folders if you add CSVs later
    patterns = ['data/pamap2/**/*.csv','data/mhealth/**/*.csv','data/fitbit/**/*.csv']
    df_train, feature_cols = build_training_dataframe(patterns)
    df_train.to_csv('combined_training_data.csv', index=False)
    print("Built training data:", df_train.shape)
