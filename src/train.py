import joblib, argparse, mlflow, pandas as pd
from .constants import *
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
)

def apply_scaler(scaler, X_train, X_val):
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled

def log_metrics(y_val, y_pred):
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    accuracy = accuracy_score(y_val, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.log_metric("true_negatives", tn)
    mlflow.log_metric("false_positives", fp)
    mlflow.log_metric("false_negatives", fn)
    mlflow.log_metric("true_positives", tp)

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
    X_train, X_val = apply_scaler(MinMaxScaler(), X_train, X_val)

    mlflow.set_experiment("HDFS_OCSVM")
    with mlflow.start_run(run_name=args.run_name):
        print("Training Started: ", args.run_name)
        model_name = f"hdfs_ocsvm_{args.run_name}"
        model = OneClassSVM(nu=args.nu, kernel='rbf', gamma=args.gamma)
        model.fit(X_train)
        y_pred = pd.Series(model.predict(X_val)).map({1: 0, -1: 1})
        log_metrics(y_val, y_pred)
        mlflow.sklearn.log_model(model, model_name)
        joblib.dump(model, args.output_path / f"{model_name}.joblib")
        print(f"Model saved at {args.output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="HDFS_OCSVM")
    parser.add_argument("--nu", type=float, default=0.05)
    parser.add_argument("--gamma", type=str, default="scale")
    parser.add_argument("--output_path", type=str, default=ROOT_DIR / "models")
    args = parser.parse_args()
    main(args)