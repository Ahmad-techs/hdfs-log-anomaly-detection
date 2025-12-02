import joblib, argparse, mlflow, pandas as pd
from .constants import *
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, precision_recall_curve
)
from matplotlib import pyplot as plt
from sklearn import set_config

set_config(transform_output="pandas")

def apply_scaler(scaler, X_train, X_val):
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled

def log_metrics(y_val, y_pred, scores):
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    accuracy = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()

    mlflow.log_metrics({
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tn": tn, "fp": fp,
        "fn": fn, "tp": tp
    })

    # Confusion matrix
    plt.figure(figsize=(4,4))
    plt.imshow(cm, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    mlflow.log_figure(plt.gcf(), "confusion_matrix.png")
    plt.close()

    # Precision-recall curve
    prec_vals, rec_vals, _ = precision_recall_curve(y_val, scores)
    plt.figure()
    plt.plot(rec_vals, prec_vals)
    plt.title("Precision-Recall Curve")
    mlflow.log_figure(plt.gcf(), "pr_curve.png")
    plt.close()


def main(args):
    df = pd.read_csv(DATA_DIR / "processed" / "hdfs_processed.csv")
    X = df.drop(columns='Label')
    y = df['Label']
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size = 0.25,
        random_state=SEED,
        stratify=y
    )
    new_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    new_df = new_df.rename(columns={y_train.name: 'Label'})
    X_train = new_df[new_df['Label'] == 1].drop(columns='Label')
    scaler = MinMaxScaler()
    X_train, X_val = apply_scaler(scaler, X_train, X_val)
    print(X_train.columns)
    joblib.dump(scaler, args.output_path / f"scaler.joblib")
    mlflow.set_experiment("HDFS_OCSVM")
    with mlflow.start_run(run_name=args.run_name):
        print("Training Started: ", args.run_name)
        model_name = f"hdfs_ocsvm_{args.run_name}"
        model = OneClassSVM(nu=args.nu, kernel='rbf', gamma=args.gamma)
        model.fit(X_train)
        y_pred = pd.Series(model.predict(X_val)).map({1: 1, -1: 0})
        mlflow.sklearn.log_model(model, model_name)
        joblib.dump(model, args.output_path / f"{model_name}.joblib")

        scores = model.decision_function(X_val)
        log_metrics(y_val, y_pred, scores)

        plt.hist(scores, bins=50)
        plt.title("Decision Function Score Distribution")
        mlflow.log_figure(plt.gcf(), "decision_scores.png")

        print(f"Model saved at {args.output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="HDFS_OCSVM")
    parser.add_argument("--nu", type=float, default=0.05)
    parser.add_argument("--gamma", type=str, default="scale")
    parser.add_argument("--output_path", type=str, default=ROOT_DIR / "models")
    args = parser.parse_args()
    main(args)