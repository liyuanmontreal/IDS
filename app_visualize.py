
import streamlit as st
import pandas as pd, joblib, os
st.title('IDS : XGBoost demo')
st.markdown('Upload a CSV with the same columns used in training (or use the provided sample in data/).')
uploaded = st.file_uploader('Upload CSV', type=['csv'])
model_path = 'outputs/xgb_model.joblib'
if os.path.exists(model_path):
    model_obj = joblib.load(model_path)
else:
    model_obj = None
if uploaded:
    df = pd.read_csv(uploaded)
    st.write('Preview:')
    st.dataframe(df.head())
    if st.button('Predict'):
        if model_obj is None:
            st.error('No trained model found. Run src/train_xgb.py first.')
        else:
            preproc = model_obj['preproc']
            from src.preprocess import preprocess
            res = preprocess(df, label_col='label' if 'label' in df.columns else None, fit_objects={'label_encoders': preproc['label_encoders'], 'scaler': preproc['scaler']})
            X = res['X'].values
            preds = model_obj['model'].predict(X)
            labels = ['normal' if p==0 else 'attack' for p in preds]
            st.write(pd.DataFrame({'prediction': labels}))
else:
    st.write('No file uploaded. Try running training with the sample data:')
    st.write('python src/train_xgb.py --input data/mini_ids_sample.csv')
