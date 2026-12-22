"""Run offline. Production only needs the coefficient and aggregate JSON files."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scoring import BANDS, OPTIONS, ROOT, features, score


def save(name, obj):
    (ROOT / name).write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    data = pd.read_csv(ROOT / "tel_churn.csv")
    groups = {**OPTIONS, "tenure_group": BANDS}
    decoded = {}
    for key, values in groups.items():
        flags = data[[f"{key}_{v}" for v in values]]
        if not (flags.isin([0, 1]).all().all() and flags.sum(axis=1).eq(1).all()):
            raise ValueError(f"Invalid one-hot encoding for {key}")
        decoded[key] = flags.idxmax(axis=1).str.slice(len(key)+1)
    frame = pd.DataFrame(decoded)
    frame["tenure"] = frame.tenure_group.str.split().str[0].astype(int)
    frame[["MonthlyCharges", "TotalCharges", "Churn"]] = data[["MonthlyCharges", "TotalCharges", "Churn"]]
    records = frame.to_dict("records")
    # Whitelist only the same service and billing variables available to the API.
    x = pd.DataFrame([features(row) for row in records]).fillna(0).sort_index(axis=1)
    y = data.Churn
    train, test = train_test_split(data.index, test_size=.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(x.loc[train])
    clf = LogisticRegression(C=.1, max_iter=1500).fit(scaler.transform(x.loc[train]), y.loc[train])
    p = clf.predict_proba(scaler.transform(x.loc[test]))[:, 1]
    truth = y.loc[test]
    model = dict(version="LR-1.0", intercept=clf.intercept_[0],
                 terms=dict(zip(x.columns, zip(scaler.mean_, clf.coef_[0] / scaler.scale_))))
    np.testing.assert_allclose(p, [score(records[i], model)[0] for i in test], atol=1e-10)
    metrics = dict(train=len(train), test=len(test), auc=roc_auc_score(truth, p),
                   ap=average_precision_score(truth, p), brier=brier_score_loss(truth, p),
                   base=float(truth.mean()), thresholds={})
    for t in range(1, 100):
        metrics["thresholds"][t] = confusion_matrix(truth, p >= t/100, labels=[0, 1]).ravel().tolist()
    # Cumulative lift at fixed outreach capacities on the untouched holdout.
    ranked = truth.to_numpy()[np.argsort(-p, kind="stable")]
    metrics["outreach"] = []
    for fraction in (.1, .2, .3, .5):
        size = round(len(test) * fraction)
        metrics["outreach"].append(dict(percent=round(100 * fraction), contacts=size,
                                        found=int(ranked[:size].sum()), total=int(ranked.sum())))
    # Observed rates per score band expose over- and under-estimation.
    metrics["calibration"] = []
    for band in range(5):
        mask = np.minimum((p*5).astype(int), 4) == band
        if mask.any():
            metrics["calibration"].append(dict(low=20*band, count=int(mask.sum()),
                                               predicted=float(p[mask].mean()), actual=float(truth[mask].mean())))
    g = frame.groupby(["Contract", "InternetService", "tenure_group", "PaymentMethod"])
    summary = g.agg(n=("Churn", "size"), lost=("Churn", "sum"), charges=("MonthlyCharges", "sum")).reset_index()
    save("model.json", model)
    save("analytics.json", dict(metrics=metrics, segments=summary.round(2).to_dict("records")))
    print(len(frame), "records. ROC AUC", metrics["auc"], "AP", metrics["ap"], "Brier", metrics["brier"],
          "TN FP FN TP", metrics["thresholds"][50])


if __name__ == "__main__":
    main()
