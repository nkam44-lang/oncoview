import csv
import io
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, send_file, request
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


def aggregate_longitudinal(root, split):
    split_dir = root / split
    frames = []
    if not split_dir.exists():
        return pd.DataFrame(columns=["USUBJID"])

    for path in sorted(split_dir.glob("*.csv")):
        data = pd.read_csv(path)
        if "USUBJID" not in data.columns:
            continue
        day_columns = [column for column in data.columns if column.endswith("DAY")]
        numeric_columns = [
            column for column in data.columns
            if column not in {"USUBJID", *day_columns}
            and pd.api.types.is_numeric_dtype(data[column])
        ]
        categorical_columns = [
            column for column in data.columns
            if column not in {"USUBJID", *day_columns}
            and column not in numeric_columns
        ]
        pieces = []
        prefix = path.stem
        if numeric_columns:
            numeric = data.groupby("USUBJID", sort=False)[numeric_columns].agg(
                ["count", "mean", "std", "min", "max"]
            )
            numeric.columns = [
                f"{prefix}_{column}_{stat}" for column, stat in numeric.columns
            ]
            pieces.append(numeric)
        if categorical_columns:
            categorical = data.groupby("USUBJID", sort=False)[categorical_columns].agg(
                lambda values: values.astype("string").nunique(dropna=True)
            )
            categorical.columns = [
                f"{prefix}_{column}_nunique" for column in categorical.columns
            ]
            pieces.append(categorical)
        if pieces:
            aggregated = pieces[0].join(pieces[1:], how="outer")
            aggregated.index.name = "USUBJID"
            frames.append(aggregated)

    if not frames:
        return pd.DataFrame(columns=["USUBJID"])
    return pd.concat(frames, axis=1).reset_index()


def make_features(root, split):
    main = pd.read_csv(root / f"{split}.csv")
    longitudinal = aggregate_longitudinal(root, split)
    return main.merge(longitudinal, on="USUBJID", how="left", validate="one_to_one")


def find_dataset_root(base):
    for candidate in [base, *[p for p in base.rglob("train.csv") if p.is_file()]]:
        if candidate.is_dir() and (candidate / "train.csv").exists():
            return candidate
        if candidate.is_file():
            parent = candidate.parent
            if (parent / "test.csv").exists():
                return parent
    return None


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                lambda frame: frame.select_dtypes(include=np.number).columns.tolist(),
            ),
            (
                "categorical",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore")),
                ]),
                lambda frame: frame.select_dtypes(exclude=np.number).columns.tolist(),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=3000,
            random_state=42,
        )),
    ])


def generate_demo_data():
    rng = np.random.default_rng(42)
    train_rows = 240
    test_rows = 60

    def make_main(count, is_train):
        ages = rng.normal(54, 11, count).clip(25, 85)
        ecog = rng.choice([0, 1, 2, 3], count, p=[0.12, 0.45, 0.34, 0.09])
        stage = rng.choice(["I", "II", "III", "IV"], count, p=[0.12, 0.38, 0.36, 0.14])
        marker = rng.normal(52, 20, count).clip(5, 110)
        if is_train:
            progress = (
                (ages > 58).astype(int)
                + (ecog >= 2).astype(int)
                + (stage.isin(["III", "IV"]) if hasattr(stage, "isin") else np.isin(stage, ["III", "IV"])).astype(int)
                + (rng.random(count) < 0.22).astype(int)
            )
            progress = (progress >= 2).astype(int)
            frame = pd.DataFrame({
                "USUBJID": [f"SUB-{i+1:04d}" for i in range(count)],
                "PROGRESS": progress,
                "PROGRESSDAY": rng.integers(30, 365, count),
                "AGE": ages,
                "ECOG": ecog,
                "STAGE": stage,
                "TUMOR_MARKER": marker,
            })
        else:
            frame = pd.DataFrame({
                "USUBJID": [f"TST-{i+1:04d}" for i in range(count)],
                "AGE": ages,
                "ECOG": ecog,
                "STAGE": stage,
                "TUMOR_MARKER": marker,
            })
        return frame

    temp = tempfile.mkdtemp(prefix="oncoview-demo-")
    root = Path(temp)
    (root / "train").mkdir()
    (root / "test").mkdir()
    make_main(train_rows, True).to_csv(root / "train.csv", index=False)
    make_main(test_rows, False).to_csv(root / "test.csv", index=False)

    train_ids = pd.read_csv(root / "train.csv")["USUBJID"]
    test_ids = pd.read_csv(root / "test.csv")["USUBJID"]
    for name, ids in (("train", train_ids), ("test", test_ids)):
        records = []
        for subject in ids:
            for visit in range(1, rng.integers(2, 6)):
                records.append({
                    "USUBJID": subject,
                    "VSDAY": visit * 28,
                    "WEIGHT": round(rng.normal(68, 12), 1),
                    "SYSTOLIC_BP": round(rng.normal(122, 16), 1),
                    "ECOG_STATUS": int(rng.choice([0, 1, 2, 3], p=[0.12, 0.45, 0.34, 0.09]))
                })
        pd.DataFrame(records).to_csv(root / name / "vitals.csv", index=False)
    return root


def run_model(root, cv_splits=5):
    if not (root / "train.csv").exists() or not (root / "test.csv").exists():
        raise ValueError("The dataset must contain train.csv and test.csv at the selected root.")

    train = make_features(root, "train")
    test = make_features(root, "test")
    if "PROGRESS" not in train.columns:
        raise ValueError("train.csv must include a PROGRESS target column.")

    y = train["PROGRESS"].astype(int)
    test_ids = test["USUBJID"].copy()
    train = train.drop(columns=["PROGRESS", "PROGRESSDAY", "USUBJID"], errors="ignore")
    test = test.drop(columns=["USUBJID", "PROGRESS", "PROGRESSDAY"], errors="ignore")
    train, test = train.align(test, join="left", axis=1, fill_value=np.nan)

    if y.nunique() < 2:
        raise ValueError("PROGRESS must contain at least two classes.")

    pipeline = build_pipeline()
    fold_count = min(cv_splits, y.value_counts().min())
    if fold_count < 2:
        raise ValueError("There are too few observations for cross-validation.")
    cv = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        pipeline, train, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    pipeline.fit(train, y)
    test_probabilities = pipeline.predict_proba(test)[:, 1]
    submission = pd.DataFrame({
        "USUBJID": test_ids,
        "prediction": test_probabilities,
    })

    return {
        "subjects": len(y),
        "testSubjects": len(test_ids),
        "features": train.shape[1],
        "progressCount": int(y.sum()),
        "rocAuc": float(roc_auc_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "accuracy": float(accuracy_score(y, probabilities >= 0.5)),
        "cvFolds": fold_count,
        "submission": submission,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/demo", methods=["POST"])
def demo():
    try:
        result = run_model(generate_demo_data())
        result["demo"] = True
        submission = result.pop("submission")
        output = io.StringIO()
        submission.to_csv(output, index=False)
        result["preview"] = submission.head(12).to_dict(orient="records")
        result["csv"] = output.getvalue()
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/run", methods=["POST"])
def run():
    temp = tempfile.mkdtemp(prefix="oncoview-")
    base = Path(temp)
    try:
        zip_file = request.files.get("dataset")
        if not zip_file:
            raise ValueError("Upload a ZIP archive containing train.csv and test.csv.")
        zip_path = base / "dataset.zip"
        zip_file.save(zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(base)
        root = find_dataset_root(base)
        if root is None:
            raise ValueError("Could not find train.csv and test.csv in the uploaded archive.")

        folds = int(request.form.get("folds", 5))
        result = run_model(root, cv_splits=folds)
        result["demo"] = False
        submission = result.pop("submission")
        output = io.StringIO()
        submission.to_csv(output, index=False)
        result["preview"] = submission.head(12).to_dict(orient="records")
        result["csv"] = output.getvalue()
        return jsonify(result)
    except (zipfile.BadZipFile, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Processing failed: {exc}"}), 500


@app.route("/api/download", methods=["POST"])
def download():
    csv_text = request.json.get("csv", "") if request.is_json else ""
    return send_file(
        io.BytesIO(csv_text.encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="submission.csv",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
