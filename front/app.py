import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
MONITORING_DIR = ROOT / "monitoring"
PROCESSED_DIR = ROOT / "data" / "processed"

DATASETS = ["household", "appliances"]
SPLITS = ["train", "val", "test"]
MODEL_TYPES = ["xgboost", "random_forest"]


def _api_get(path, timeout=10):
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def _api_post(path, payload, timeout=30):
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def get_datasets():
    try:
        data = _api_get("/datasets")
        return data.get("datasets", DATASETS)
    except Exception:
        return DATASETS


def get_local_feature_list(dataset_name):
    path = MODELS_DIR / f"{dataset_name}_features.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def get_local_target(dataset_name):
    targets = {"household": "global_active_power", "appliances": "appliances"}
    return targets.get(dataset_name, "target")


def get_dataset_info(dataset_name):
    try:
        return _api_get(f"/datasets/{dataset_name}/info")
    except Exception as api_err:
        # Local fallback
        try:
            features = get_local_feature_list(dataset_name)
            info = {
                "name": dataset_name,
                "target": get_local_target(dataset_name),
                "n_features": len(features),
                "train_rows": None,
                "val_rows": None,
                "test_rows": None,
                "train_start": "N/A",
                "train_end": "N/A",
                "test_start": "N/A",
                "test_end": "N/A",
                "source": "local",
            }
            for split in SPLITS:
                p = PROCESSED_DIR / f"{dataset_name}_{split}.parquet"
                if p.exists():
                    df = pd.read_parquet(p)
                    info[f"{split}_rows"] = len(df)
                    info[f"{split}_start"] = str(df.index.min())
                    info[f"{split}_end"] = str(df.index.max())
            if info["train_rows"] is None:
                info["warning"] = f"API indisponible ({api_err}). Donnees locales non trouvees."
            return info
        except Exception as local_err:
            return {"error": f"API indisponible ({api_err}) ; fallback local impossible ({local_err})"}


def get_data_sample(dataset_name, split, n_rows):
    try:
        return _api_post("/data/sample", {"dataset": dataset_name, "split": split, "n_rows": int(n_rows)})
    except Exception as api_err:
        # Local fallback
        try:
            p = PROCESSED_DIR / f"{dataset_name}_{split}.parquet"
            if not p.exists():
                return {"error": f"API indisponible ({api_err}) et fichier local absent: {p}"}
            df = pd.read_parquet(p).head(int(n_rows))
            return {
                "index": [str(idx) for idx in df.index],
                "columns": list(df.columns),
                "data": df.values.tolist(),
                "shape": [len(df), len(df.columns)],
            }
        except Exception as local_err:
            return {"error": f"API indisponible ({api_err}) ; fallback local impossible ({local_err})"}


def get_features(dataset_name):
    try:
        return _api_get(f"/datasets/{dataset_name}/features")
    except Exception as api_err:
        features = get_local_feature_list(dataset_name)
        if features:
            return {
                "dataset": dataset_name,
                "target": get_local_target(dataset_name),
                "n_features": len(features),
                "features": features,
                "source": "local",
            }
        return {"error": f"API indisponible ({api_err}) et features locales introuvables."}


def get_comparison_results(dataset_name):
    path = RESULTS_DIR / f"{dataset_name}_comparison.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def get_available_models():
    models = []
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*.joblib")):
            name = p.stem
            if name.endswith("_scaler"):
                continue
            # expected format: <model_type>_<dataset>
            for ds in DATASETS:
                suffix = f"_{ds}"
                if name.endswith(suffix):
                    models.append({"model_type": name[: -len(suffix)], "dataset": ds, "path": str(p)})
                    break
    return models


def load_model(dataset_name, model_type="xgboost"):
    try:
        return _api_post("/model/load", {"model_type": model_type, "dataset": dataset_name})
    except Exception as e:
        return {"error": str(e)}


def make_prediction(dataset_name, features_dict):
    try:
        return _api_post("/predict", {"dataset": dataset_name, "features": features_dict})
    except Exception as e:
        return {"error": str(e)}


def detect_anomalies(dataset_name, n_points, contamination, n_injected):
    try:
        return _api_post(
            "/anomalies/detect",
            {
                "dataset": dataset_name,
                "n_points": int(n_points),
                "contamination": float(contamination),
                "n_injected": int(n_injected),
            },
            timeout=60,
        )
    except Exception as e:
        return {"error": str(e)}


def forecast_horizon(dataset_name, horizon_label, offset):
    horizon = 24 if horizon_label == "24 heures" else 168
    try:
        return _api_post(
            "/predict/horizon",
            {"dataset": dataset_name, "horizon": horizon, "offset": int(offset)},
            timeout=120,
        )
    except Exception as e:
        return {"error": str(e)}


def _safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def build_feature_payload(dataset_name, feature_list, base_values):
    """Build a full feature dict for the selected dataset.
    base_values may contain hour/dayofweek/month/is_weekend and dataset-specific numeric fields.
    Missing features are filled with 0.0; lag/rolling features are derived from the target lag_1 when available.
    """
    values = dict(base_values or {})
    hour = int(_safe_float(values.get("hour", 12), 12)) % 24
    dayofweek = int(_safe_float(values.get("dayofweek", 0), 0)) % 7
    month = int(_safe_float(values.get("month", 1), 1))
    if month < 1:
        month = 1
    if month > 12:
        month = 12
    is_weekend = int(_safe_float(values.get("is_weekend", 1 if dayofweek >= 5 else 0), 0))
    is_holiday = int(_safe_float(values.get("is_holiday", 0), 0))

    payload = {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "hour_sin": float(pd.np.sin(2 * pd.np.pi * hour / 24)) if hasattr(pd, "np") else float(__import__("math").sin(2 * __import__("math").pi * hour / 24)),
        "hour_cos": float(__import__("math").cos(2 * __import__("math").pi * hour / 24)),
        "month_sin": float(__import__("math").sin(2 * __import__("math").pi * month / 12)),
        "month_cos": float(__import__("math").cos(2 * __import__("math").pi * month / 12)),
        "dow_sin": float(__import__("math").sin(2 * __import__("math").pi * dayofweek / 7)),
        "dow_cos": float(__import__("math").cos(2 * __import__("math").pi * dayofweek / 7)),
    }
    # Fix hour_sin computed with pd.np guard above (keep it simple/robust)
    import math
    payload["hour_sin"] = float(math.sin(2 * math.pi * hour / 24))
    payload["hour_cos"] = float(math.cos(2 * math.pi * hour / 24))
    payload["month_sin"] = float(math.sin(2 * math.pi * month / 12))
    payload["month_cos"] = float(math.cos(2 * math.pi * month / 12))
    payload["dow_sin"] = float(math.sin(2 * math.pi * dayofweek / 7))
    payload["dow_cos"] = float(math.cos(2 * math.pi * dayofweek / 7))

    # copy user-provided numeric values
    for k, v in values.items():
        if k in payload:
            continue
        payload[k] = _safe_float(v, 0.0)

    # derive target lags/rollings if missing
    target = get_local_target(dataset_name)
    lag1_key = f"{target}_lag_1"
    lag1 = _safe_float(payload.get(lag1_key, values.get(lag1_key, 0.0)), 0.0)
    defaults = {
        f"{target}_lag_1": lag1,
        f"{target}_lag_2": _safe_float(payload.get(f"{target}_lag_2", lag1 * 0.98), lag1 * 0.98),
        f"{target}_lag_3": _safe_float(payload.get(f"{target}_lag_3", lag1 * 1.02), lag1 * 1.02),
        f"{target}_lag_24": _safe_float(payload.get(f"{target}_lag_24", lag1 * 1.05), lag1 * 1.05),
        f"{target}_lag_48": _safe_float(payload.get(f"{target}_lag_48", lag1 * 1.03), lag1 * 1.03),
        f"{target}_lag_168": _safe_float(payload.get(f"{target}_lag_168", lag1 * 1.00), lag1 * 1.00),
        f"{target}_rollmean_3": _safe_float(payload.get(f"{target}_rollmean_3", lag1), lag1),
        f"{target}_rollstd_3": _safe_float(payload.get(f"{target}_rollstd_3", abs(lag1) * 0.05), abs(lag1) * 0.05),
        f"{target}_rollmean_6": _safe_float(payload.get(f"{target}_rollmean_6", lag1), lag1),
        f"{target}_rollstd_6": _safe_float(payload.get(f"{target}_rollstd_6", abs(lag1) * 0.08), abs(lag1) * 0.08),
        f"{target}_rollmean_24": _safe_float(payload.get(f"{target}_rollmean_24", lag1), lag1),
        f"{target}_rollstd_24": _safe_float(payload.get(f"{target}_rollstd_24", abs(lag1) * 0.10), abs(lag1) * 0.10),
    }
    for k, v in defaults.items():
        payload.setdefault(k, float(v))

    # Ensure every requested feature exists
    result = {}
    for feat in feature_list:
        result[feat] = float(_safe_float(payload.get(feat, 0.0), 0.0))
    return result

def format_info(info):
    if not info:
        return "Aucune information disponible."
    if "error" in info:
        return f"Erreur: {info['error']}"

    def _fmt(v):
        if v is None:
            return "N/A"
        if isinstance(v, float):
            return f"{v:,.4f}"
        if isinstance(v, int):
            return f"{v:,}".replace(",", " ")
        return str(v)

    source = info.get("source", "api")
    warning = info.get("warning")
    md = f"""### Informations dataset: {str(info.get('name', '')).upper()}

| Metrique | Valeur |
|---|---:|
| Variable cible | `{info.get('target', 'N/A')}` |
| Nombre de features | {_fmt(info.get('n_features'))} |
| Lignes train | {_fmt(info.get('train_rows'))} |
| Lignes validation | {_fmt(info.get('val_rows'))} |
| Lignes test | {_fmt(info.get('test_rows'))} |
| Debut train | {_fmt(info.get('train_start'))} |
| Fin train | {_fmt(info.get('train_end'))} |
| Debut test | {_fmt(info.get('test_start'))} |
| Fin test | {_fmt(info.get('test_end'))} |
| Source | {source} |
"""
    if warning:
        md += f"\n> ⚠️ {warning}\n"
    return md


def format_sample(sample):
    if not sample:
        return pd.DataFrame(), "Aucun echantillon."
    if "error" in sample:
        return pd.DataFrame(), f"Erreur: {sample['error']}"
    df = pd.DataFrame(sample.get("data", []), columns=sample.get("columns", []), index=sample.get("index", []))
    msg = f"Echantillon charge: {df.shape[0]} lignes x {df.shape[1]} colonnes."
    return df, msg


def format_features(features):
    if not features:
        return "Aucune feature disponible."
    if "error" in features:
        return f"Erreur: {features['error']}"
    feature_list = features.get("features", [])
    target = features.get("target", "N/A")
    source = features.get("source", "api")
    lines = [
        f"### Features dataset: {str(features.get('dataset', '')).upper()}",
        "",
        f"- **Cible:** `{target}`",
        f"- **Nombre de features:** {len(feature_list)}",
        f"- **Source:** {source}",
        "",
        "#### Liste",
    ]
    for i, feat in enumerate(feature_list, 1):
        lines.append(f"{i}. `{feat}`")
    return "\n".join(lines)


def format_prediction(result):
    if not result:
        return "Aucun resultat."
    if "error" in result:
        return f"Erreur: {result['error']}"
    prediction = float(result.get("prediction", 0.0))
    dataset = result.get("dataset", "")
    model = result.get("model_type", "")
    # household est en kW ; appliances est une energie en Wh sur une heure
    if dataset == "appliances":
        value, watts = f"{prediction:.1f} Wh", prediction
    else:
        value, watts = f"{prediction:.4f} kW", prediction * 1000
    return f"""### Resultat de la prediction

| Metrique | Valeur |
|---|---:|
| Prediction | **{value}** |
| Puissance moyenne | **{watts:.0f} W** |
| Dataset | {dataset} |
| Modele | {model} |

Le modele predit **{value}** pour l'heure suivante."""


def create_time_series_plot(df, target_col):
    if df is None or len(df) == 0 or target_col not in df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index.astype(str),
            y=df[target_col],
            mode="lines+markers",
            name=target_col,
            line=dict(color="#2563eb", width=2),
            marker=dict(size=4),
        )
    )
    fig.update_layout(
        title=f"Evolution de {target_col}",
        xaxis_title="Date",
        yaxis_title=target_col,
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def build_comparison_plot(df, metric="mae"):
    if df is None or len(df) == 0 or "model" not in df.columns or metric not in df.columns:
        return None
    plot_df = df.copy().sort_values(metric, ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["model"],
                y=plot_df[metric],
                text=[f"{v:.4f}" for v in plot_df[metric]],
                textposition="auto",
                marker_color="#0ea5e9",
            )
        ]
    )
    fig.update_layout(
        title=f"Comparaison des modeles ({metric.upper()})",
        xaxis_title="Modele",
        yaxis_title=metric.upper(),
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def load_monitoring_report(dataset_name):
    path = MONITORING_DIR / f"{dataset_name}_drift_train_vs_test.json"
    if not path.exists():
        return {"error": f"Rapport de drift introuvable: {path}"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"error": str(e)}


def format_drift_summary(report):
    if not report:
        return "Aucun rapport."
    if "error" in report:
        return f"Erreur: {report['error']}"
    features = report.get("features", {})
    rows = []
    drift_count = 0
    for name, vals in features.items():
        psi = vals.get("psi")
        psi_drift = bool(vals.get("psi_drift", 0))
        ks_p = vals.get("ks_p_value")
        ks_drift = bool(vals.get("ks_drift", 0))
        status = "DRIFT" if (psi_drift or ks_drift) else "OK"
        if status == "DRIFT":
            drift_count += 1
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "psi_drift": psi_drift,
                "ks_p_value": ks_p,
                "ks_drift": ks_drift,
                "status": status,
            }
        )
    df = pd.DataFrame(rows)
    overall = report.get("overall_drift")
    summary = (
        f"### Monitoring drift\n\n"
        f"- **Overall drift:** {overall}\n"
        f"- **Features en drift:** {drift_count} / {len(rows)}\n"
        f"- **Seuils (indicatifs):** PSI > 0.2 ou KS p-value < 0.05\n"
    )
    return summary, df


def build_drift_plot(df):
    if df is None or len(df) == 0:
        return None
    plot_df = df.copy()
    plot_df["psi"] = pd.to_numeric(plot_df["psi"], errors="coerce")
    plot_df = plot_df.sort_values("psi", ascending=False).head(20)
    colors = ["#dc2626" if s == "DRIFT" else "#16a34a" for s in plot_df["status"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["feature"],
                y=plot_df["psi"],
                marker_color=colors,
                text=plot_df["status"],
                textposition="auto",
            )
        ]
    )
    fig.add_hline(y=0.2, line_dash="dash", line_color="#f59e0b", annotation_text="Seuil PSI 0.2")
    fig.update_layout(
        title="Top 20 features par PSI (drift)",
        xaxis_title="Feature",
        yaxis_title="PSI",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=20, t=60, b=120),
        xaxis_tickangle=-45,
    )
    return fig

# --------------------------- UI handlers ---------------------------

def ui_get_info(dataset_name):
    return format_info(get_dataset_info(dataset_name))


def ui_load_sample(dataset_name, split, n_rows):
    df, msg = format_sample(get_data_sample(dataset_name, split, n_rows))
    if df.empty:
        return df, msg, None
    return df, msg, df


def ui_plot_sample(df_state, dataset_name):
    if df_state is None or isinstance(df_state, dict) or len(df_state) == 0:
        return None
    if not isinstance(df_state, pd.DataFrame):
        try:
            df_state = pd.DataFrame(df_state)
        except Exception:
            return None
    info = get_dataset_info(dataset_name)
    target = info.get("target") if isinstance(info, dict) else get_local_target(dataset_name)
    if target not in df_state.columns:
        # fallback to last numeric column
        num_cols = [c for c in df_state.columns if pd.api.types.is_numeric_dtype(df_state[c])]
        target = num_cols[-1] if num_cols else None
    if target is None:
        return None
    return create_time_series_plot(df_state, target)


def ui_get_features(dataset_name):
    return format_features(get_features(dataset_name))


def ui_refresh_models():
    models = get_available_models()
    if not models:
        return "Aucun modele .joblib local trouve (hors scaler). Vous pouvez quand meme tester le chargement via l'API."
    lines = ["### Modeles locaux detectes", ""]
    for m in models:
        lines.append(f"- `{m['model_type']}` / `{m['dataset']}` -> `{m['path']}`")
    return "\n".join(lines)


def ui_load_model(dataset_name, model_type):
    res = load_model(dataset_name, model_type)
    if "error" in res:
        return f"Erreur chargement modele: {res['error']}"
    return f"Modele charge: {res.get('model_type')} ({res.get('dataset')}) - statut: {res.get('status', 'ok')}"


def ui_predict_household(dataset_name, model_type, hour, dayofweek, month, is_weekend,
                         gap_lag1, grp_lag1, voltage_lag1, gi_lag1, sub1, sub2, sub3):
    # Ensure model is loaded (best effort) then predict
    _ = load_model(dataset_name, model_type)
    feature_list = get_local_feature_list(dataset_name)
    if not feature_list:
        # try API
        feat_info = get_features(dataset_name)
        feature_list = feat_info.get("features", []) if isinstance(feat_info, dict) else []
    if not feature_list:
        return "Erreur: impossible de recuperer la liste des features."

    base = {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "is_weekend": 1 if str(is_weekend).lower() in ("1", "true", "oui", "yes") else 0,
        "global_active_power_lag_1": gap_lag1,
        "global_reactive_power_lag_1": grp_lag1,
        "voltage_lag_1": voltage_lag1,
        "global_intensity_lag_1": gi_lag1,
        "sub_metering_1_lag_1": sub1,
        "sub_metering_2_lag_1": sub2,
        "sub_metering_3_lag_1": sub3,
    }
    payload = build_feature_payload(dataset_name, feature_list, base)
    result = make_prediction(dataset_name, payload)
    return format_prediction(result)


def ui_predict_appliances(dataset_name, model_type, hour, dayofweek, month, is_weekend,
                          appliances_lag1, lights_lag1, t1, rh1, t2, rh2, t_out, rh_out):
    _ = load_model(dataset_name, model_type)
    feature_list = get_local_feature_list(dataset_name)
    if not feature_list:
        feat_info = get_features(dataset_name)
        feature_list = feat_info.get("features", []) if isinstance(feat_info, dict) else []
    if not feature_list:
        return "Erreur: impossible de recuperer la liste des features."

    base = {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "is_weekend": 1 if str(is_weekend).lower() in ("1", "true", "oui", "yes") else 0,
        "appliances_lag_1": appliances_lag1,
        "lights_lag_1": lights_lag1,
        "t1_lag_1": t1,
        "rh_1_lag_1": rh1,
        "t2_lag_1": t2,
        "rh_2_lag_1": rh2,
        "t_out_lag_1": t_out,
        "rh_out_lag_1": rh_out,
    }
    payload = build_feature_payload(dataset_name, feature_list, base)
    result = make_prediction(dataset_name, payload)
    return format_prediction(result)


def ui_compare(dataset_name, metric):
    df = get_comparison_results(dataset_name)
    if df is None or len(df) == 0:
        return None, "Aucun fichier de comparaison trouve pour ce dataset."
    return df, build_comparison_plot(df, metric=metric)


def ui_anomalies(dataset_name, n_points, contamination, n_injected):
    r = detect_anomalies(dataset_name, n_points, contamination, n_injected)
    if "error" in r:
        return f"Erreur: {r['error']}", None
    x = r.get("timestamps", [])
    y = r.get("values", [])
    idx = r.get("anomalies", [])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Consommation", line=dict(color="#2563eb")))
    if idx:
        fig.add_trace(
            go.Scatter(
                x=[x[i] for i in idx if i < len(x)],
                y=[y[i] for i in idx if i < len(y)],
                mode="markers",
                name="Anomalie",
                marker=dict(color="#dc2626", size=9, symbol="x"),
            )
        )
    fig.update_layout(
        title="Detection d'anomalies",
        xaxis_title="Date",
        yaxis_title="Consommation",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    msg = f"**{r.get('n_anomalies', 0)} anomalies detectees** sur {len(y)} points."
    if r.get("n_injected", 0):
        msg += f" Pics artificiels retrouves: {r.get('n_injected_detected', 0)}/{r.get('n_injected', 0)}."
    return msg, fig


def ui_forecast(dataset_name, horizon_label, offset):
    r = forecast_horizon(dataset_name, horizon_label, offset)
    if "error" in r:
        return f"Erreur: {r['error']}", None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.get("timestamps", []), y=r.get("actual", []), mode="lines", name="Reel", line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=r.get("timestamps", []), y=r.get("predictions", []), mode="lines", name="Prevision", line=dict(color="#f97316", dash="dash")))
    fig.update_layout(
        title=f"Prevision vs Reel ({horizon_label})",
        xaxis_title="Date",
        yaxis_title="Consommation",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    mae = r.get("mae")
    mae_baseline = r.get("mae_baseline")
    msg = f"**MAE modele:** {mae:.4f}" if isinstance(mae, (int, float)) else "MAE modele: N/A"
    if isinstance(mae_baseline, (int, float)):
        msg += f"  |  **MAE baseline (semaine precedente):** {mae_baseline:.4f}"
    return msg, fig


def ui_drift(dataset_name):
    report = load_monitoring_report(dataset_name)
    if not isinstance(report, dict) or "error" in report:
        err = report.get("error", "Rapport invalide") if isinstance(report, dict) else "Rapport invalide"
        return f"Erreur: {err}", pd.DataFrame(), None
    summary, df = format_drift_summary(report)
    return summary, df, build_drift_plot(df)


def ui_api_status():
    try:
        return _api_get("/", timeout=5)
    except Exception as e:
        return {"status": "offline", "error": str(e), "api_url": API_URL}


# --------------------------- Gradio app ---------------------------

def build_app():
    with gr.Blocks(title="Prediction Energie - Interface") as demo:
        gr.Markdown(
            """
# Prediction de la consommation energetique

Interface frontend du projet (exploration, prediction, anomalies, prevision, monitoring).
> Si l'API n'est pas lancee, certaines fonctions utilisent les fichiers locaux (`models/`, `results/`, `monitoring/`).
            """
        )

        with gr.Tabs():
            # 1. Vue d'ensemble
            with gr.Tab("Vue d'ensemble"):
                gr.Markdown("### Informations generales sur les datasets")
                with gr.Row():
                    ds_info = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    info_btn = gr.Button("Afficher infos", variant="primary")
                info_out = gr.Markdown()
                info_btn.click(fn=ui_get_info, inputs=ds_info, outputs=info_out)
                demo.load(fn=ui_get_info, inputs=ds_info, outputs=info_out)

            # 2. Exploration
            with gr.Tab("Exploration des donnees"):
                gr.Markdown("### Visualiser un echantillon des donnees")
                with gr.Row():
                    ds_ex = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    split_ex = gr.Dropdown(choices=SPLITS, value="train", label="Split")
                    n_rows_ex = gr.Slider(5, 100, value=10, step=5, label="Nombre de lignes")
                    sample_btn = gr.Button("Charger echantillon", variant="primary")
                sample_msg = gr.Markdown()
                sample_df = gr.Dataframe(label="Echantillon", interactive=False, wrap=True)
                sample_state = gr.State(None)
                with gr.Row():
                    plot_btn = gr.Button("Afficher graphique", variant="secondary")
                sample_plot = gr.Plot(label="Graphique temporel")
                sample_btn.click(fn=ui_load_sample, inputs=[ds_ex, split_ex, n_rows_ex], outputs=[sample_df, sample_msg, sample_state])
                plot_btn.click(fn=ui_plot_sample, inputs=[sample_state, ds_ex], outputs=sample_plot)

            # 3. Features
            with gr.Tab("Features"):
                gr.Markdown("### Liste des features utilisees par le modele")
                with gr.Row():
                    ds_feat = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    feat_btn = gr.Button("Afficher features", variant="primary")
                feat_out = gr.Markdown()
                feat_btn.click(fn=ui_get_features, inputs=ds_feat, outputs=feat_out)

            # 4. Prediction
            with gr.Tab("Prediction"):
                gr.Markdown("### Prediction de la consommation (heure suivante)")
                gr.Markdown("Charge le modele via l'API (`/model/load`) puis envoie une prediction (`/predict`). Les features manquantes sont completees automatiquement.")
                with gr.Row():
                    model_status_btn = gr.Button("Voir modeles locaux", variant="secondary")
                model_status = gr.Markdown()
                model_status_btn.click(fn=ui_refresh_models, outputs=model_status)

                with gr.Tabs():
                    with gr.Tab("Household"):
                        with gr.Row():
                            hh_model = gr.Dropdown(choices=MODEL_TYPES, value="xgboost", label="Modele")
                            hh_load_btn = gr.Button("Charger modele", variant="secondary")
                        hh_load_out = gr.Markdown()
                        gr.Markdown("#### Entrees principales")
                        with gr.Row():
                            hh_hour = gr.Slider(0, 23, value=20, step=1, label="Heure")
                            hh_dow = gr.Slider(0, 6, value=5, step=1, label="Jour semaine (0=lundi)")
                            hh_month = gr.Slider(1, 12, value=12, step=1, label="Mois")
                            hh_weekend = gr.Radio(choices=[0, 1], value=1, label="Week-end")
                        with gr.Row():
                            hh_gap = gr.Number(value=1.2, label="Global active power lag 1 (kW)")
                            hh_grp = gr.Number(value=0.2, label="Global reactive power lag 1")
                            hh_v = gr.Number(value=230.0, label="Voltage lag 1 (V)")
                            hh_gi = gr.Number(value=5.2, label="Global intensity lag 1 (A)")
                        with gr.Row():
                            hh_sub1 = gr.Number(value=0.0, label="Sub metering 1 lag 1")
                            hh_sub2 = gr.Number(value=1.0, label="Sub metering 2 lag 1")
                            hh_sub3 = gr.Number(value=10.0, label="Sub metering 3 lag 1")
                        hh_pred_btn = gr.Button("Predire (Household)", variant="primary")
                        hh_pred_out = gr.Markdown()
                        hh_load_btn.click(fn=lambda m: ui_load_model("household", m), inputs=hh_model, outputs=hh_load_out)
                        hh_pred_btn.click(
                            fn=lambda m, h, dow, mo, we, gap, grp, v, gi, s1, s2, s3: ui_predict_household(
                                "household", m, h, dow, mo, we, gap, grp, v, gi, s1, s2, s3
                            ),
                            inputs=[hh_model, hh_hour, hh_dow, hh_month, hh_weekend, hh_gap, hh_grp, hh_v, hh_gi, hh_sub1, hh_sub2, hh_sub3],
                            outputs=hh_pred_out,
                        )

                    with gr.Tab("Appliances"):
                        with gr.Row():
                            ap_model = gr.Dropdown(choices=MODEL_TYPES, value="xgboost", label="Modele")
                            ap_load_btn = gr.Button("Charger modele", variant="secondary")
                        ap_load_out = gr.Markdown()
                        gr.Markdown("#### Entrees principales")
                        with gr.Row():
                            ap_hour = gr.Slider(0, 23, value=18, step=1, label="Heure")
                            ap_dow = gr.Slider(0, 6, value=2, step=1, label="Jour semaine (0=lundi)")
                            ap_month = gr.Slider(1, 12, value=3, step=1, label="Mois")
                            ap_weekend = gr.Radio(choices=[0, 1], value=0, label="Week-end")
                        with gr.Row():
                            ap_lag1 = gr.Number(value=60.0, label="Appliances lag 1 (Wh)")
                            ap_lights = gr.Number(value=20.0, label="Lights lag 1")
                            ap_t1 = gr.Number(value=20.0, label="T1 lag 1 (C)")
                            ap_rh1 = gr.Number(value=40.0, label="RH_1 lag 1 (%)")
                        with gr.Row():
                            ap_t2 = gr.Number(value=19.0, label="T2 lag 1 (C)")
                            ap_rh2 = gr.Number(value=40.0, label="RH_2 lag 1 (%)")
                            ap_tout = gr.Number(value=5.0, label="T_out lag 1 (C)")
                            ap_rhout = gr.Number(value=70.0, label="RH_out lag 1 (%)")
                        ap_pred_btn = gr.Button("Predire (Appliances)", variant="primary")
                        ap_pred_out = gr.Markdown()
                        ap_load_btn.click(fn=lambda m: ui_load_model("appliances", m), inputs=ap_model, outputs=ap_load_out)
                        ap_pred_btn.click(
                            fn=lambda m, h, dow, mo, we, lag1, lights, t1, rh1, t2, rh2, tout, rhout: ui_predict_appliances(
                                "appliances", m, h, dow, mo, we, lag1, lights, t1, rh1, t2, rh2, tout, rhout
                            ),
                            inputs=[ap_model, ap_hour, ap_dow, ap_month, ap_weekend, ap_lag1, ap_lights, ap_t1, ap_rh1, ap_t2, ap_rh2, ap_tout, ap_rhout],
                            outputs=ap_pred_out,
                        )

            # 5. Prevision long terme
            with gr.Tab("Prevision long terme"):
                gr.Markdown("### Prevision multi-horizon (24h / 7 jours)")
                with gr.Row():
                    hz_ds = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    hz_h = gr.Radio(choices=["24 heures", "7 jours"], value="24 heures", label="Horizon")
                    hz_off = gr.Slider(0, 240, value=0, step=24, label="Decalage du depart (heures)")
                hz_btn = gr.Button("Lancer la prevision", variant="primary")
                hz_msg = gr.Markdown()
                hz_plot = gr.Plot()
                hz_btn.click(fn=ui_forecast, inputs=[hz_ds, hz_h, hz_off], outputs=[hz_msg, hz_plot])

            # 6. Anomalies
            with gr.Tab("Anomalies"):
                gr.Markdown("### Detection d'anomalies de consommation")
                with gr.Row():
                    an_ds = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    an_n = gr.Slider(100, 2000, value=500, step=100, label="Nombre de points")
                    an_cont = gr.Slider(0.005, 0.1, value=0.01, step=0.005, label="Sensibilite (contamination)")
                    an_inj = gr.Slider(0, 20, value=0, step=1, label="Pics artificiels (test)")
                an_btn = gr.Button("Detecter", variant="primary")
                an_msg = gr.Markdown()
                an_plot = gr.Plot()
                an_btn.click(fn=ui_anomalies, inputs=[an_ds, an_n, an_cont, an_inj], outputs=[an_msg, an_plot])

            # 7. Comparaison
            with gr.Tab("Comparaison modeles"):
                gr.Markdown("### Comparaison des performances (fichiers `results/`)")
                with gr.Row():
                    cmp_ds = gr.Dropdown(choices=DATASETS + ["weather"], value="household", label="Dataset / comparaison")
                    cmp_metric = gr.Dropdown(choices=["mae", "rmse", "mape"], value="mae", label="Metrique")
                    cmp_btn = gr.Button("Afficher comparaison", variant="primary")
                cmp_df = gr.Dataframe(label="Tableau comparatif", interactive=False)
                cmp_plot = gr.Plot(label="Graphique comparatif")
                cmp_btn.click(fn=ui_compare, inputs=[cmp_ds, cmp_metric], outputs=[cmp_df, cmp_plot])

            # 8. Monitoring drift
            with gr.Tab("Monitoring drift"):
                gr.Markdown("### Rapport de drift (fichiers `monitoring/`)")
                with gr.Row():
                    dr_ds = gr.Dropdown(choices=DATASETS, value="household", label="Dataset")
                    dr_btn = gr.Button("Charger rapport", variant="primary")
                dr_msg = gr.Markdown()
                dr_df = gr.Dataframe(label="Details par feature", interactive=False, wrap=True)
                dr_plot = gr.Plot(label="PSI par feature")
                dr_btn.click(fn=ui_drift, inputs=dr_ds, outputs=[dr_msg, dr_df, dr_plot])

            # 9. API status
            with gr.Tab("API Status"):
                gr.Markdown("### Etat de l'API backend")
                with gr.Row():
                    st_btn = gr.Button("Verifier API", variant="primary")
                st_out = gr.JSON(label="Reponse API")
                st_btn.click(fn=ui_api_status, outputs=st_out)

        gr.Markdown(
            """
---
**Notes**
- La prediction envoie les features principales saisies et complete automatiquement les autres features attendues par le modele.
- Les onglets Comparaison et Monitoring lisent les artefacts locaux du projet.
- Pour les onglets relies a l'API, lancer: `python -m src.api.main` (ou `python deploy_app.py`).
            """
        )
    return demo


demo = build_app()

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False)

