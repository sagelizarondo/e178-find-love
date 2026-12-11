"""Refit Team 9's final logistic regression and export it for the website.

Reproduces the cleaning, split and final model from code.ipynb (cells 6, 9, 20, 21, 74):
  StandardScaler + LogisticRegression(l2, C=0.01, liblinear, class_weight="balanced"),
  38 forward-selected features, 3-fold GroupKFold by wave, decision threshold 0.5.

Usage:
  python export_model.py "Speed Dating Data.csv"            # writes docs/model.json
  python export_model.py "Speed Dating Data.csv" out.json   # custom output path

Prints CV / test F-beta so you can check them against the report (CV 0.396, test 0.337).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BETA = np.sqrt(2)
C = 0.01
THRESHOLD = 0.5
RARE_CAREER_DATES = 50  # careers chosen in fewer than 50 dates are merged into 15 ("Other")

FEATURES = [  # code.ipynb cell 21 (already sorted)
    "art_m", "attr1_1_f", "career_c_f_11.0", "career_c_f_15.0", "career_c_f_3.0",
    "career_c_f_4.0", "career_c_f_5.0", "career_c_f_6.0", "career_c_f_7.0",
    "career_c_m_10.0", "career_c_m_15.0", "career_c_m_2.0", "career_c_m_5.0",
    "career_c_m_9.0", "date_f", "dining_m", "fun1_1_f", "fun1_1_m", "fun3_1_m",
    "gaming_f", "go_out_m", "hiking_m", "imprelig_m", "intel1_1_f", "intel1_1_m",
    "intel3_1_f", "movies_f", "reading_m", "samerace", "shar1_1_m", "shopping_f",
    "shopping_m", "sinc3_1_f", "sinc3_1_m", "sports_f", "theater_f", "tv_f", "tv_m",
]


def clean(df):
    """code.ipynb cell 6, unchanged in behaviour."""
    drop_cols = (
        df.columns[df.isnull().mean() > 0.4].tolist()
        + ["id", "idg", "partner", "position", "positin1", "condtn", "round", "order"]
        + ["race", "field", "career", "from", "zipcode", "field_cd", "goal", "exphappy"]
        + ["attr", "sinc", "intel", "fun", "amb", "shar", "like", "prob", "met", "dec",
           "match_es", "satis_2", "length", "numdat_2", "attr_o", "sinc_o", "intel_o",
           "fun_o", "amb_o", "shar_o", "like_o", "prob_o", "met_o", "dec_o"]
        + [c for c in df.columns if c.endswith("_2")]
        + [c for c in df.columns if c.endswith("4_1")]
        + [c for c in df.columns if c.endswith("2_1")]
        + ["age_o", "race_o", "pf_o_att", "pf_o_sin", "pf_o_int", "pf_o_fun", "pf_o_amb", "pf_o_sha"]
    )
    clean_data = df.drop(columns=[c for c in dict.fromkeys(drop_cols) if c in df.columns])

    pair_cols = ["iid", "pid", "wave", "int_corr", "samerace", "match"]
    person_cols = [c for c in clean_data.columns if c not in pair_cols + ["gender"]]
    people = clean_data.groupby("iid")[person_cols].first()
    women = clean_data[clean_data["gender"] == 0][pair_cols]
    combined = (women.merge(people.add_suffix("_f"), left_on="iid", right_index=True)
                     .merge(people.add_suffix("_m"), left_on="pid", right_index=True))
    combined = combined.dropna()  # no imputation: any date with a blank answer is dropped

    kept_careers = {}
    for col in ["career_c_f", "career_c_m"]:
        counts = combined[col].value_counts()
        rare = counts[counts < RARE_CAREER_DATES].index
        combined[col] = combined[col].replace(rare, 15)
        kept_careers[col] = sorted(int(v) for v in combined[col].unique())
    combined = pd.get_dummies(combined, columns=["career_c_f", "career_c_m"], drop_first=True, dtype=int)
    return combined, kept_careers


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "Speed Dating Data.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "docs" / "model.json"

    df = pd.read_csv(csv, encoding="ISO-8859-1")
    combined, kept_careers = clean(df)
    waves = combined["wave"]
    x = combined.drop(columns=["match", "iid", "pid", "wave"])
    y = combined["match"]
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7).split(x, y, groups=waves))
    x_train, y_train, g_train = x.iloc[train_idx], y.iloc[train_idx], waves.iloc[train_idx]
    x_test, y_test = x.iloc[test_idx], y.iloc[test_idx]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", penalty="l2", C=C,
                                     class_weight="balanced", random_state=SEED)),
    ])
    scorer = make_scorer(fbeta_score, beta=BETA)
    cv = cross_validate(pipe, x_train[FEATURES], y_train, groups=g_train,
                        cv=GroupKFold(n_splits=3), scoring=scorer, return_train_score=True)
    pipe.fit(x_train[FEATURES], y_train)
    test_prob = pipe.predict_proba(x_test[FEATURES])[:, 1]
    test_f = fbeta_score(y_test, test_prob >= THRESHOLD, beta=BETA)

    def baseline(rate):
        return (1 + BETA**2) * rate / (BETA**2 * rate + 1)

    print(f"Cleaned data: {combined.shape[0]} dates x {x.shape[1]} features")
    print(f"Train {len(x_train)} dates, test {len(x_test)} dates, test waves {sorted(waves.iloc[test_idx].unique().tolist())}")
    print(f"Baseline (predict all match): CV {baseline(y_train.mean()):.4f}  test {baseline(y_test.mean()):.4f}")
    print(f"Final LR: train {cv['train_score'].mean():.4f}  CV {cv['test_score'].mean():.4f}  test {test_f:.4f}")
    print("Report says: CV 0.396, test 0.337")
    print(f"Share of test dates flagged as match at threshold {THRESHOLD}: {np.mean(test_prob >= THRESHOLD):.2f}")

    scaler, model = pipe.named_steps["scaler"], pipe.named_steps["model"]
    survey_cols = [c for c in FEATURES if not c.startswith("career_c") and c != "samerace"]
    model_json = {
        "description": "Team 9 E178 final logistic regression (forward feature selection). "
                       "p = sigmoid(intercept + sum(coef * (x - mean) / scale)).",
        "features": FEATURES,
        "mean": scaler.mean_.round(8).tolist(),
        "scale": scaler.scale_.round(8).tolist(),
        "coef": model.coef_[0].round(8).tolist(),
        "intercept": round(float(model.intercept_[0]), 8),
        "threshold": THRESHOLD,
        "C": C,
        "careers_kept": {"woman": kept_careers["career_c_f"], "man": kept_careers["career_c_m"]},
        "career_other_code": 15,
        "career_reference_code": 1,
        "train_ranges": {c: [float(x_train[c].min()), float(x_train[c].max())] for c in survey_cols},
        "test_probabilities_sorted": np.sort(test_prob).round(5).tolist(),
        "scores": {
            "cv_fbeta": round(float(cv["test_score"].mean()), 4),
            "test_fbeta": round(float(test_f), 4),
            "baseline_cv": round(float(baseline(y_train.mean())), 4),
            "baseline_test": round(float(baseline(y_test.mean())), 4),
            "test_match_rate": round(float(y_test.mean()), 4),
            "n_test": int(len(y_test)),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model_json, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
