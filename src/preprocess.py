
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_csv(path):
    df = pd.read_csv(path)
    return df

def preprocess(df, label_col='label', fit_objects=None):
    df = df.copy()
    df.fillna(0, inplace=True)
    cat_cols = [c for c in df.columns if df[c].dtype == 'object' and c != label_col]
    le_dict = {}
    if fit_objects and 'label_encoders' in fit_objects:
        le_dict = fit_objects['label_encoders']
        for c in cat_cols:
            if c in le_dict:
                df[c] = le_dict[c].transform(df[c].astype(str))
            else:
                le = LabelEncoder()
                df[c] = le.fit_transform(df[c].astype(str))
                le_dict[c] = le
    else:
        for c in cat_cols:
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c].astype(str))
            le_dict[c] = le
    num_cols = [c for c in df.columns if c not in cat_cols + ([label_col] if label_col in df.columns else [])]
    scaler = None
    if fit_objects and 'scaler' in fit_objects:
        scaler = fit_objects['scaler']
        df[num_cols] = scaler.transform(df[num_cols])
    else:
        scaler = StandardScaler()
        if len(num_cols)>0:
            df[num_cols] = scaler.fit_transform(df[num_cols])
    out = {'X': df[num_cols + cat_cols], 'y': None, 'label_encoders': le_dict, 'scaler': scaler}
    if label_col in df.columns:
        out['y'] = df[label_col].astype(str).values
    return out
