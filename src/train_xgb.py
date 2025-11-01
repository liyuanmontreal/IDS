
import argparse, os, joblib, json
import sys
sys.path.append('.')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import xgboost as xgb
from src.preprocess import load_csv, preprocess

def train(input_csv, model_out, report_out, cm_out):
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    df = load_csv(input_csv)
    res = preprocess(df)
    X = res['X'].values
    y_raw = res['y']
    if y_raw is None:
        raise ValueError('Input CSV must contain a label column for training.')
    # simplify to binary: normal vs attack (all non-'normal' => attack)
    y_binary = [0 if v=='normal' else 1 for v in y_raw]
    le = LabelEncoder()
    y = le.fit_transform(y_binary)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100, max_depth=6)
    clf.fit(X_train, y_train)
    joblib.dump({'model': clf, 'label_encoder': le, 'preproc': res}, model_out)
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    with open(report_out, 'w') as f:
        json.dump(report, f, indent=2)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['normal','attack'])
    disp.plot()
    plt.title('Confusion Matrix')
    plt.savefig(cm_out)
    print('Training complete. Model saved to', model_out)
    print('Report saved to', report_out)
    print('Confusion matrix saved to', cm_out)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--model_out', default='outputs/xgb_model.joblib')
    p.add_argument('--report_out', default='outputs/report.json')
    p.add_argument('--cm_out', default='outputs/confusion_matrix.png')
    args = p.parse_args()
    train(args.input, args.model_out, args.report_out, args.cm_out)
