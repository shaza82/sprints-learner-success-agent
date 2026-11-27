"""Feature engineering: pandas cleaning + imputation (kept separate from model code)."""
import numpy as np
import pandas as pd

QUIZ_COLS = [f"week_{i}_quiz" for i in range(1, 6)]


def clean_learners(rows):
    """Turn raw rows into a clean DataFrame.

    Imputation strategy for missing engagement metrics and quiz scores:
      * a missing-value indicator is kept for every quiz (a skipped quiz is itself a risk signal),
      * missing quiz scores are filled with the learner's own mean of observed quizzes
        (falling back to the cohort median if the learner has none),
      * missing project scores are filled with the median of the learners who submitted.
    """
    df = pd.DataFrame(rows)
    for c in QUIZ_COLS + ["project_score"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["dropped_out"] = df["dropped_out"].astype(int)
    for c in QUIZ_COLS:
        df[f"{c}_missing"] = df[c].isna().astype(int)
    df["project_missing"] = df["project_score"].isna().astype(int)
    own_mean = df[QUIZ_COLS].mean(axis=1)
    for c in QUIZ_COLS:
        df[c] = df[c].fillna(own_mean).fillna(df[c].median())
    df["project_score_imputed"] = df["project_score"].fillna(df["project_score"].median())
    return df


def engineer(df):
    """Structured engagement features for the classifier."""
    q = df[QUIZ_COLS].to_numpy(dtype=float)
    weeks = np.arange(1, 6)
    slope = np.array([np.polyfit(weeks, row, 1)[0] for row in q])
    feats = pd.DataFrame({
        "mean_quiz": q.mean(axis=1),
        "min_quiz": q.min(axis=1),
        "last_quiz": q[:, -1],
        "trend_slope": slope,
        "n_missing_quizzes": df[[f"{c}_missing" for c in QUIZ_COLS]].sum(axis=1),
        "project_missing": df["project_missing"],
        "project_score": df["project_score_imputed"],
    })
    return feats


def sequences(df):
    """(n, 5, 2) tensor: [score/100, observed-flag] per week, for the LSTM."""
    scores = df[QUIZ_COLS].to_numpy(dtype=float) / 100.0
    observed = 1 - df[[f"{c}_missing" for c in QUIZ_COLS]].to_numpy(dtype=float)
    return np.stack([scores * observed, observed], axis=-1).astype("float32")
