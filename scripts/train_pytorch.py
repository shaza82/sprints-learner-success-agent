"""Train + evaluate the PyTorch risk classifier and LSTM sequence predictor."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from build_database import build
from db_utils import fetch_learner_rows
from features import clean_learners, engineer, sequences
from models_def import RiskClassifier, SequencePredictor

ROOT = Path(__file__).resolve().parent.parent
torch.manual_seed(0)
np.random.seed(0)


def fit_classifier(X, y, epochs=400, lr=0.01, seed=0):
    """Train RiskClassifier; positive class (High Risk) is up-weighted to limit false negatives."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    model = RiskClassifier(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    pos_weight = torch.tensor([max((y == 0).sum() / max((y == 1).sum(), 1), 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_fn(model(xt), yt).backward()
        opt.step()
    model.eval()
    return model, mu, sd


def predict(model, mu, sd, X, threshold=0.5):
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor((X - mu) / sd, dtype=torch.float32))).numpy()
    return (p >= threshold).astype(int), p


def synthetic_dataset(df, n=2000, seed=1):
    """Parametric synthetic cohort (n rows) fitted to the real data's class-conditional statistics.
    Used ONLY as a larger stress-test; clearly separate from the real 25-row evaluation."""
    rng = np.random.default_rng(seed)
    cols = [c for c in df.columns if c.startswith("week_") and c.endswith("_quiz")]
    X_rows, y_rows = [], []
    for _ in range(n):
        label = int(rng.random() < df["dropped_out"].mean())
        part = df[df["dropped_out"] == label]
        mean = part[cols].mean().to_numpy()
        base = rng.normal(mean, 14.0)
        base = np.clip(base, 0, 100)
        miss_p = 0.45 if label else 0.12
        missing = rng.random(5) < miss_p
        if label:
            missing[: rng.integers(0, 3)] = False
        proj = np.clip(rng.normal(part["project_score_imputed"].mean(), 15), 0, 100)
        X_rows.append((base, missing, proj))
        y_rows.append(label)
    import pandas as pd
    recs = []
    for (base, missing, proj), y in zip(X_rows, y_rows):
        rec = {c: (np.nan if m else v) for c, v, m in zip(cols, base, missing)}
        rec["project_score"] = np.nan if (y and rng.random() < 0.6) else proj
        rec["dropped_out"] = y
        recs.append(rec)
    return clean_learners(recs)


def main():
    conn, _ = build()
    df = clean_learners(fetch_learner_rows(conn))
    X = engineer(df).to_numpy(dtype=float)
    y = df["dropped_out"].to_numpy()
    results = {"n_real": int(len(df)), "n_high_risk": int(y.sum())}

    # (1) primary evidence: repeated stratified 5-fold CV on the real 25 learners
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    f1s, recs, precs = [], [], []
    for tr, te in rskf.split(X, y):
        m, mu, sd = fit_classifier(X[tr], y[tr])
        pred, _ = predict(m, mu, sd, X[te])
        f1s.append(f1_score(y[te], pred, zero_division=0))
        recs.append(recall_score(y[te], pred, zero_division=0))
        precs.append(precision_score(y[te], pred, zero_division=0))
    results["cv_real"] = {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                          "recall_mean": float(np.mean(recs)), "precision_mean": float(np.mean(precs)),
                          "folds": len(f1s)}

    # (2) fixed 70/30 stratified hold-out test set on the real learners
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=7)
    m, mu, sd = fit_classifier(X[tr], y[tr])
    pred, _ = predict(m, mu, sd, X[te])
    results["holdout_real"] = {"n_test": int(len(te)), "f1": float(f1_score(y[te], pred)),
                               "recall": float(recall_score(y[te], pred)),
                               "precision": float(precision_score(y[te], pred)),
                               "confusion_matrix": confusion_matrix(y[te], pred).tolist()}

    # (3) synthetic 2000-row stress test (train on 75 %, test on 25 %)
    syn = synthetic_dataset(df)
    Xs, ys = engineer(syn).to_numpy(dtype=float), syn["dropped_out"].to_numpy()
    tr_s, te_s = train_test_split(np.arange(len(ys)), test_size=0.25, stratify=ys, random_state=3)
    ms, mus, sds = fit_classifier(Xs[tr_s], ys[tr_s], epochs=300)
    preds, _ = predict(ms, mus, sds, Xs[te_s])
    results["synthetic_2000"] = {"n": int(len(ys)), "n_test": int(len(te_s)),
                                 "f1": float(f1_score(ys[te_s], preds)),
                                 "recall": float(recall_score(ys[te_s], preds)),
                                 "precision": float(precision_score(ys[te_s], preds))}

    # final classifier trained on all real learners -> saved artefact
    final, mu, sd = fit_classifier(X, y)
    torch.save({"state_dict": final.state_dict(), "mu": mu, "sd": sd,
                "features": list(engineer(df).columns)}, ROOT / "models" / "risk_classifier.pth")

    # ---- LSTM: 5-week quiz sequence -> final-project outcome (pass = score >= 60) ----
    seq = sequences(df)
    target = np.where(df["project_missing"] == 1, np.where(df["dropped_out"] == 1, 0.0, np.nan),
                      (df["project_score_imputed"] >= 60).astype(float))
    keep = ~np.isnan(target)
    S, T = seq[keep], target[keep].astype("float32")
    results["lstm_n"] = int(keep.sum())
    lstm_f1, lstm_acc = [], []
    for tr, te in RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=1).split(S, T):
        torch.manual_seed(0)
        net = SequencePredictor()
        opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        xs, ys_ = torch.tensor(S[tr]), torch.tensor(T[tr])
        for _ in range(300):
            opt.zero_grad(); loss_fn(net(xs), ys_).backward(); opt.step()
        with torch.no_grad():
            p = (torch.sigmoid(net(torch.tensor(S[te]))) >= 0.5).numpy().astype(int)
        lstm_f1.append(f1_score(T[te], p, zero_division=0)); lstm_acc.append((p == T[te]).mean())
    results["lstm_cv"] = {"f1_mean": float(np.mean(lstm_f1)), "acc_mean": float(np.mean(lstm_acc))}
    torch.manual_seed(0)
    net = SequencePredictor()
    opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad(); loss_fn(net(torch.tensor(S)), torch.tensor(T)).backward(); opt.step()
    torch.save(net.state_dict(), ROOT / "models" / "sequence_predictor.pth")
    fg = net.forget_gates(torch.tensor(S)).numpy()
    results["forget_gate_mean_by_week"] = [round(float(v), 3) for v in fg.mean(0)]

    out = ROOT / "outputs" / "metrics.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
