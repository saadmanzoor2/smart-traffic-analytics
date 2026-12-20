"""Data Mining & Machine Learning on the extracted traffic dataset.

Pipeline (KDD style):
  1. Aggregation      - detections -> fixed time windows (feature engineering)
  2. Descriptive mining - distributions, cross-tabs, peak periods
  3. Clustering       - K-Means discovers Low / Medium / High traffic states (unsupervised)
  4. Classification   - Decision Tree / Random Forest learn those states (supervised, cross-validated)
  5. Forecasting      - lag-feature regression predicts next window's vehicle count,
                        always compared against a naive baseline

Nothing here is hard-coded: every number comes from the detections of the video(s).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from . import config

VEHICLE_TYPES = list(config.VEHICLE_CLASSES.values())
CLUSTER_FEATURES = ["vehicle_count", "occupancy_pct", "avg_speed_px_s"]
CLASSIFIER_FEATURES = ["vehicle_count", "new_vehicles", "occupancy_pct", "avg_speed_px_s",
                       "heavy_ratio", "car", "motorcycle", "bus", "truck"]


# ====================================================================== 1. aggregation
def build_time_windows(detections: pd.DataFrame, duration_sec: float,
                       frame_width: int, frame_height: int,
                       window_sec: float = config.DEFAULT_WINDOW_SECONDS) -> pd.DataFrame:
    """Aggregate frame-level detections into equal time windows.

    Each output row = one time window with traffic features:
      vehicle_count   unique vehicles visible in the window
      new_vehicles    vehicles seen for the first time (traffic flow)
      car/motorcycle/bus/truck  unique vehicles per type
      heavy_ratio     (bus + truck) / vehicle_count
      occupancy_pct   average % of the frame covered by vehicle boxes (density)
      avg_speed_px_s  average vehicle movement in pixels per second
    """
    n_windows = max(1, int(np.ceil(duration_sec / window_sec)))
    base = pd.DataFrame({"window": range(n_windows)})
    base["start_sec"] = base["window"] * window_sec
    base["end_sec"] = base["start_sec"] + window_sec
    empty_cols = ["vehicle_count", "new_vehicles", *VEHICLE_TYPES, "heavy_ratio",
                  "occupancy_pct", "avg_speed_px_s", "avg_confidence"]
    if detections.empty:
        for c in empty_cols:
            base[c] = 0.0
        return base

    d = detections.sort_values(["vehicle_id", "frame"]).copy()
    d["window"] = (d["timestamp_sec"] // window_sec).astype(int).clip(upper=n_windows - 1)

    # per-detection speed: distance moved since the previous sighting of the same vehicle
    dist = np.hypot(d.groupby("vehicle_id")["center_x"].diff(),
                    d.groupby("vehicle_id")["center_y"].diff())
    dt = d.groupby("vehicle_id")["timestamp_sec"].diff()
    d["speed"] = (dist / dt).where(dt > 0)

    frame_area = float(frame_width * frame_height)
    per_frame_occ = (d.groupby(["window", "frame"])["box_area"].sum() / frame_area * 100)
    frames_per_window = d.groupby("window")["frame"].nunique()

    g = d.groupby("window")
    agg = pd.DataFrame({
        "vehicle_count": g["vehicle_id"].nunique(),
        "avg_speed_px_s": g["speed"].mean(),
        "avg_confidence": g["confidence"].mean(),
        # sum of per-frame occupancy / frames in window (frames with no vehicles add 0)
        "occupancy_pct": per_frame_occ.groupby(level=0).sum() / frames_per_window,
    })
    first_window = d.groupby("vehicle_id")["window"].min()
    agg["new_vehicles"] = first_window.value_counts()
    type_counts = (d.groupby(["window", "vehicle_type"])["vehicle_id"].nunique()
                   .unstack(fill_value=0))
    for t in VEHICLE_TYPES:
        agg[t] = type_counts[t] if t in type_counts else 0

    out = base.merge(agg, left_on="window", right_index=True, how="left")
    out = out.fillna({c: 0 for c in empty_cols})
    out["heavy_ratio"] = np.where(out["vehicle_count"] > 0,
                                  (out["bus"] + out["truck"]) / out["vehicle_count"].replace(0, 1), 0.0)
    for c in ["vehicle_count", "new_vehicles", *VEHICLE_TYPES]:
        out[c] = out[c].astype(int)
    for c in ["heavy_ratio", "occupancy_pct", "avg_speed_px_s", "avg_confidence"]:
        out[c] = out[c].astype(float).round(3)
    return out


# ====================================================================== 2. descriptive mining
def descriptive_stats(vehicles: pd.DataFrame) -> dict:
    """Frequency distributions and cross-tabs of the per-vehicle dataset."""
    if vehicles.empty:
        return {}
    return {
        "type_distribution": vehicles["vehicle_type"].value_counts(),
        "color_distribution": vehicles["color"].value_counts(),
        "direction_distribution": vehicles["direction"].value_counts(),
        "type_by_color": pd.crosstab(vehicles["vehicle_type"], vehicles["color"]),
        "type_by_direction": pd.crosstab(vehicles["vehicle_type"], vehicles["direction"]),
        "numeric_summary": vehicles[["duration_sec", "avg_confidence",
                                     "avg_speed_px_per_sec", "avg_box_area"]].describe().round(2),
    }


def find_peaks(windows: pd.DataFrame, column: str = "vehicle_count") -> dict:
    """Peak periods = windows above mean + 1 standard deviation."""
    mean, std = windows[column].mean(), windows[column].std(ddof=0)
    threshold = mean + std
    peaks = windows[windows[column] > threshold]
    top = windows.loc[windows[column].idxmax()] if len(windows) else None
    return {"mean": round(float(mean), 2), "std": round(float(std), 2),
            "threshold": round(float(threshold), 2), "peak_windows": peaks,
            "busiest_window": top}


# ====================================================================== 3. clustering
@dataclass
class ClusteringResult:
    labels: pd.Series
    centroids: pd.DataFrame
    silhouette: float | None
    elbow: pd.DataFrame
    method: str
    notes: list[str] = field(default_factory=list)


def elbow_curve(X: np.ndarray, max_k: int = 6) -> pd.DataFrame:
    ks, inertias = [], []
    for k in range(1, min(max_k, len(np.unique(X, axis=0))) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        ks.append(k)
        inertias.append(km.inertia_)
    return pd.DataFrame({"k": ks, "inertia": inertias})


def cluster_traffic(windows: pd.DataFrame, k: int = 3) -> ClusteringResult:
    """K-Means on standardised density features -> Low / Medium / High.

    Clusters have no names by themselves; we sort them by a density score
    (mean of standardised count and occupancy) and name them Low < Medium < High.
    """
    feats = windows[CLUSTER_FEATURES].astype(float)
    X = StandardScaler().fit_transform(feats)
    X = np.nan_to_num(X)
    n_unique = len(np.unique(X.round(6), axis=0))
    notes = []

    if n_unique < k:
        # not enough variety for K-Means -> fall back to quantile binning of the count
        notes.append(f"Only {n_unique} distinct traffic states; used quantile binning instead of K-Means.")
        ranks = windows["vehicle_count"].rank(method="first")
        bins = pd.qcut(ranks, q=min(k, max(1, n_unique)), labels=False)
        labels = pd.Series(np.array(config.TRAFFIC_LEVELS)[bins.astype(int)], index=windows.index)
        cent = windows.assign(level=labels).groupby("level")[CLUSTER_FEATURES].mean()
        return ClusteringResult(labels, cent.round(2), None, pd.DataFrame(), "quantile", notes)

    km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
    raw = km.labels_
    # congestion score: more vehicles + more road covered + slower movement = heavier traffic
    density = pd.Series(X[:, 0] + X[:, 1] - X[:, 2]).groupby(raw).mean().sort_values()
    mapping = {cluster: config.TRAFFIC_LEVELS[i] for i, cluster in enumerate(density.index)}
    labels = pd.Series([mapping[c] for c in raw], index=windows.index, name="traffic_level")
    sil = float(silhouette_score(X, raw)) if len(set(raw)) > 1 else None
    cent = (windows.assign(traffic_level=labels).groupby("traffic_level")[CLUSTER_FEATURES]
            .mean().reindex(config.TRAFFIC_LEVELS).round(2))
    return ClusteringResult(labels, cent, sil, elbow_curve(X), "kmeans", notes)


# ====================================================================== 4. classification
@dataclass
class ClassificationResult:
    metrics: pd.DataFrame           # model -> accuracy, macro F1
    confusion: pd.DataFrame         # best model, cross-validated
    report: str
    tree_rules: str
    feature_importance: pd.Series
    best_model_name: str
    n_splits: int
    notes: list[str] = field(default_factory=list)


def train_classifier(windows: pd.DataFrame, labels: pd.Series) -> ClassificationResult | None:
    """Compare a baseline, a Decision Tree and a Random Forest using stratified K-fold CV."""
    X = windows[CLASSIFIER_FEATURES].astype(float).fillna(0).values
    y = np.array(labels.astype(str).tolist(), dtype=object)   # plain numpy (pandas 3 uses Arrow strings)
    min_class = pd.Series(y).value_counts().min()
    n_splits = int(min(5, min_class))
    if n_splits < 2 or len(set(y)) < 2:
        return None

    models = {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5,
                                                random_state=config.RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    rows, preds = [], {}
    for name, model in models.items():
        p = cross_val_predict(model, X, y, cv=cv)
        preds[name] = p
        rows.append({"model": name, "accuracy": accuracy_score(y, p),
                     "macro_f1": f1_score(y, p, average="macro", zero_division=0)})
    metrics = pd.DataFrame(rows).set_index("model").round(3)
    best = metrics.drop(index="Baseline (majority class)")["macro_f1"].idxmax()

    order = [lvl for lvl in config.TRAFFIC_LEVELS if lvl in set(y)]
    cm = pd.DataFrame(confusion_matrix(y, preds[best], labels=order),
                      index=[f"true {o}" for o in order], columns=[f"pred {o}" for o in order])
    report = classification_report(y, preds[best], labels=order, zero_division=0)

    tree = models["Decision Tree"].fit(X, y)
    forest = models["Random Forest"].fit(X, y)
    importance = pd.Series(forest.feature_importances_, index=CLASSIFIER_FEATURES).sort_values(ascending=False)
    notes = ["Labels come from K-Means, so the classifier learns to reproduce the discovered "
             "traffic states from observable features. High accuracy shows the states are "
             "consistent and learnable, not that future traffic is known."]
    return ClassificationResult(metrics, cm, report, export_text(tree, feature_names=CLASSIFIER_FEATURES),
                                importance.round(3), best, n_splits, notes)


# ====================================================================== 5. forecasting
@dataclass
class ForecastResult:
    metrics: pd.DataFrame
    test_frame: pd.DataFrame        # time, actual, predictions per model
    next_window_count: float | None
    next_window_level: str | None
    best_model_name: str
    n_train: int
    n_test: int
    reliable: bool
    notes: list[str] = field(default_factory=list)


def make_lag_features(windows: pd.DataFrame, target: str = "vehicle_count",
                      lags: int = 3, group: str | None = None) -> pd.DataFrame:
    """Supervised dataset from a time series: predict the next value from the last `lags` values."""
    df = windows.copy()
    gb = df.groupby(group)[target] if group else df[target]
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = gb.shift(i)
    df["rolling_mean_3"] = (df.groupby(group)[target] if group else df[target]).transform(
        lambda s: s.shift(1).rolling(3).mean())
    return df.dropna(subset=[f"lag_{i}" for i in range(1, lags + 1)] + ["rolling_mean_3"])


def _level_for_count(count: float, centroids: pd.DataFrame) -> str:
    c = centroids["vehicle_count"].dropna()
    return str((c - count).abs().idxmin()) if len(c) else "Unknown"


def forecast_next_window(windows: pd.DataFrame, centroids: pd.DataFrame,
                         group: str | None = None, test_fraction: float = 0.25) -> ForecastResult | None:
    """Time-ordered train/test split; compare Naive, Linear Regression and Random Forest."""
    data = make_lag_features(windows, group=group)
    feats = ["lag_1", "lag_2", "lag_3", "rolling_mean_3"]
    if len(data) < 8:
        return None
    n_test = max(2, int(round(len(data) * test_fraction)))
    train, test = data.iloc[:-n_test], data.iloc[-n_test:]
    y_train, y_test = train["vehicle_count"], test["vehicle_count"]

    preds = {"Naive (last value)": test["lag_1"].values}
    lr = LinearRegression().fit(train[feats], y_train)
    preds["Linear Regression"] = lr.predict(test[feats])
    rf = RandomForestRegressor(n_estimators=300, max_depth=4, random_state=config.RANDOM_STATE)
    rf.fit(train[feats], y_train)
    preds["Random Forest"] = rf.predict(test[feats])

    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "MAE": mean_absolute_error(y_test, p),
                     "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
                     "R2": r2_score(y_test, p) if y_test.nunique() > 1 else np.nan})
    metrics = pd.DataFrame(rows).set_index("model").round(3)
    best = metrics["MAE"].idxmin()

    # forecast for the window after the last observed one, using the best ML model refit on all data
    series = windows[windows[group] == windows[group].iloc[-1]] if group else windows
    last = series["vehicle_count"].values
    next_count, next_level = None, None
    if len(last) >= 3:
        x_next = pd.DataFrame([[last[-1], last[-2], last[-3], last[-3:].mean()]], columns=feats)
        if best == "Naive (last value)":
            next_count = float(last[-1])
        else:
            model = (LinearRegression() if best == "Linear Regression"
                     else RandomForestRegressor(n_estimators=300, max_depth=4,
                                                random_state=config.RANDOM_STATE))
            model.fit(data[feats], data["vehicle_count"])
            next_count = float(max(0.0, model.predict(x_next)[0]))
        next_level = _level_for_count(next_count, centroids)

    test_frame = pd.DataFrame({"start_sec": test["start_sec"].values, "actual": y_test.values,
                               **{k: np.round(v, 2) for k, v in preds.items()}})
    reliable = len(data) >= 50
    notes = []
    if not reliable:
        notes.append(f"Only {len(data)} usable rows ({len(train)} train / {len(test)} test). Forecasts are a demonstration of the method; "
                     "process more / longer videos of the same camera to make them reliable.")
    if best == "Naive (last value)":
        notes.append("No ML model beat the naive baseline on this data, so the baseline is used.")
    return ForecastResult(metrics, test_frame, next_count, next_level, best,
                          len(train), len(test), reliable, notes)


# ====================================================================== history
def load_history(runs_dir: Path = config.RUNS_DIR) -> pd.DataFrame:
    """Concatenate windows.csv of every processed run (historical observations)."""
    frames = []
    for csv in sorted(Path(runs_dir).glob("*/windows.csv")):
        df = pd.read_csv(csv)
        df["run"] = csv.parent.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_full_analysis(run_dir: Path, window_sec: float = config.DEFAULT_WINDOW_SECONDS) -> dict:
    """Load a run's CSVs, compute windows + all mining results, and save windows.csv."""
    import json
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    det = pd.read_csv(run_dir / "detections.csv")
    veh = pd.read_csv(run_dir / "vehicles.csv")
    w, h = summary.get("processed_resolution") or (summary["video"]["width"], summary["video"]["height"])
    duration = summary["processed_frames"] * summary["settings"]["frame_stride"] / summary["video"]["fps"]

    # Data cleaning: keep only confirmed vehicles (tracks that survived the min-frames filter)
    # and give each vehicle one consistent type (YOLO's class can flicker between frames).
    det = det[det["vehicle_id"].isin(veh["vehicle_id"])].copy()
    det["vehicle_type"] = det["vehicle_id"].map(veh.set_index("vehicle_id")["vehicle_type"])

    windows = build_time_windows(det, duration, w, h, window_sec)
    clustering = cluster_traffic(windows)
    windows["traffic_level"] = clustering.labels
    windows.to_csv(run_dir / "windows.csv", index=False)
    return {
        "summary": summary, "detections": det, "vehicles": veh, "windows": windows,
        "descriptive": descriptive_stats(veh), "peaks": find_peaks(windows),
        "clustering": clustering,
        "classification": train_classifier(windows, clustering.labels),
        "forecast": forecast_next_window(windows, clustering.centroids),
    }
