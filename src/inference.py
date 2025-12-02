from .constants import *
import joblib, argparse, pandas as pd
from sklearn import set_config

set_config(transform_output="pandas")

def main(args):
    inputs = args.features
    if len(inputs) < 29:
        inputs.extend([0] * (29 - len(inputs)))
        raise Warning("Number of features should be at least 29. Padding the input with zeros.")
    elif len(inputs) > 29:
        inputs = inputs[:29]
        raise Warning("Number of features exceeds 29. Only the first 29 features have been selected.")

    scaler = joblib.load(args.scaler_path)
    model = joblib.load(args.model_path)
    X = pd.DataFrame([{f"E{i + 1}": e for i, e in enumerate(inputs)}])
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)
    pred_mapped = ["Normal" if x == 1 else "Anomalous" for x in y_pred]
    score = model.decision_function(X_scaled).tolist()
    return {"prediction": pred_mapped[0], "score": score[0]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default= MODELS_DIR / "hdfs_ocsvm_iter1.joblib")
    parser.add_argument("--features", type=int, nargs='+', default=[0] * 29)
    parser.add_argument("--scaler_path", type=str, default= MODELS_DIR / "scaler.joblib")

    args = parser.parse_args()
    results = main(args)
    print(results)