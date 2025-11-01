
import os,sys
sys.path.append('.')
import argparse, joblib
from src.preprocess import load_csv, preprocess
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def evaluate(model_joblib, test_csv, cm_out='outputs/eval_cm.png'):
    obj = joblib.load(model_joblib)
    model = obj['model']
    preproc = obj['preproc']
    df = load_csv(test_csv)
    res = preprocess(df, label_col='label', fit_objects={'label_encoders': preproc['label_encoders'], 'scaler': preproc['scaler']})
    X = res['X'].values
    y_raw = res['y']
    if y_raw is None:
        raise ValueError('Test CSV must contain label column.')
    y = [0 if v=='normal' else 1 for v in y_raw]
    y_pred = model.predict(X)
    print(classification_report(y, y_pred))
    cm = confusion_matrix(y, y_pred)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    plt.title('Confusion Matrix')
    plt.savefig(cm_out)
    print('Saved confusion matrix to', cm_out)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--test', required=True)
    args = p.parse_args()
    evaluate(args.model, args.test)
