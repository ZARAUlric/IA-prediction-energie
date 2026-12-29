"""Exécuté pendant la construction : décompresse les données et prépare les modèles."""
import zipfile
from pathlib import Path

import joblib
from xgboost import XGBRegressor

zipfile.ZipFile("energie_data_v1.zip").extractall("data/processed")

from src.data.loader import load_dataset, get_target, get_xy  # noqa: E402
from src.models.horizon import get_model  # noqa: E402

path = Path("models/xgboost_appliances.joblib")
if not path.exists():
    X, y = get_xy(load_dataset("appliances", "train"), get_target("appliances"))
    model = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.03,
                         subsample=0.8, objective="reg:absoluteerror", random_state=42)
    joblib.dump(model.fit(X, y), path)

for dataset in ["household", "appliances"]:
    get_model(dataset).save_model(f"models/horizon_{dataset}.json")
