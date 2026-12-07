from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)

# ============================================================
# CARGA DEL MODELO IVULES V4
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "risk_calculator.joblib"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"No se encontró {MODEL_PATH}. "
        f"Coloca {MODEL_FILENAME} en la misma carpeta que app_prod.py."
    )

calculator = joblib.load(MODEL_PATH)

required_keys = ("model", "model_A", "model_A_feature", "top_features")
missing_keys = [key for key in required_keys if key not in calculator]
if missing_keys:
    raise RuntimeError(
        f"El artefacto IVULES V4 no contiene las claves requeridas: {missing_keys}"
    )

# Modelo B: variables clínicas, excluyendo historia_ivu_ultima_visita.
model = calculator["model"]
model_A = calculator["model_A"]
model_A_feature = calculator["model_A_feature"]
top_features = [c for c in calculator["top_features"] if c != model_A_feature]
# El JOBLIB almacena el peso como fracción (0.40 = 40%).
# La API y el frontend trabajan en porcentaje (40 = 40%).
_raw_default_weight_A = float(calculator.get("weight_model_A", 0.40))
DEFAULT_WEIGHT_MODEL_A = (
    _raw_default_weight_A * 100.0
    if 0.0 <= _raw_default_weight_A <= 1.0
    else _raw_default_weight_A
)
DEFAULT_WEIGHT_MODEL_A = float(np.clip(DEFAULT_WEIGHT_MODEL_A, 0.0, 100.0))
DEFAULT_WEIGHT_MODEL_B = 100.0 - DEFAULT_WEIGHT_MODEL_A
threshold = float(calculator.get("threshold", 0.5))
base_probability = float(calculator.get("base_probability", 0.0))
model_name = calculator.get("model_name", type(model).__name__)
scenario = calculator.get("best_scenario", calculator.get("scenario"))

# ============================================================
# RECUPERAR LOS PIPELINES ENTRENADOS DE CALIBRATEDCLASSIFIERCV
# ============================================================
def get_fitted_pipelines(calibrated_model):
    """Obtiene los pipelines ajustados dentro de CalibratedClassifierCV."""
    pipelines = []

    calibrated_classifiers = getattr(
        calibrated_model, "calibrated_classifiers_", []
    )

    for calibrated_fold in calibrated_classifiers:
        candidate = None

        # sklearn recientes usan estimator; versiones anteriores pueden
        # exponer base_estimator.
        for attr in ("estimator", "base_estimator"):
            obj = getattr(calibrated_fold, attr, None)
            if obj is not None and hasattr(obj, "named_steps"):
                candidate = obj
                break

        if candidate is not None:
            pipelines.append(candidate)

    # Compatibilidad con otras versiones de scikit-learn.
    if not pipelines:
        for attr in ("estimator_", "base_estimator_", "estimator"):
            candidate = getattr(calibrated_model, attr, None)
            if candidate is not None and hasattr(candidate, "named_steps"):
                pipelines.append(candidate)
                break

    if not pipelines:
        raise RuntimeError(
            "No se pudieron recuperar los pipelines dentro de "
            "CalibratedClassifierCV. Comprueba la versión de scikit-learn "
            "utilizada para entrenar y cargar el joblib."
        )

    return pipelines


fitted_pipelines = get_fitted_pipelines(model)

for pipe in fitted_pipelines:
    if "preprocessor" not in pipe.named_steps:
        raise RuntimeError(
            "No se encontró el paso 'preprocessor' en el pipeline V4."
        )

# El pipeline V4 utiliza ColumnTransformer con pasos llamados 'num' y 'cat'.
preprocessor = fitted_pipelines[0].named_steps["preprocessor"]

numeric_cols = []
categorical_cols = []

for name, transformer, cols in preprocessor.transformers_:
    if name == "num":
        numeric_cols = list(cols)
    elif name == "cat":
        categorical_cols = list(cols)

# Se unen las categorías observadas en todos los folds calibrados.
# Esto evita depender exclusivamente de las categorías del primer fold.
category_lookup = {col: [] for col in categorical_cols}

for pipe in fitted_pipelines:
    prep = pipe.named_steps["preprocessor"]
    named_transformers = getattr(prep, "named_transformers_", {})
    cat_pipeline = named_transformers.get("cat")

    if cat_pipeline is None or cat_pipeline == "drop":
        continue

    if hasattr(cat_pipeline, "named_steps"):
        encoder = cat_pipeline.named_steps.get("onehot")
        if encoder is not None and hasattr(encoder, "categories_"):
            for col, categories in zip(categorical_cols, encoder.categories_):
                for category in categories:
                    if not any(
                        type(category) == type(existing) and category == existing
                        for existing in category_lookup[col]
                    ):
                        category_lookup[col].append(category)


# ============================================================
# NORMALIZACIÓN Y PREPARACIÓN DE DATOS DEL PACIENTE
# ============================================================
def is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_categorical_value(col, value):
    if is_missing(value):
        return np.nan

    categories = category_lookup.get(col, [])

    if isinstance(value, str):
        value_clean = value.strip()

        for category in categories:
            if str(category).strip().casefold() == value_clean.casefold():
                return category

        # El OneHotEncoder del entrenamiento usa handle_unknown='ignore'.
        return value_clean

    for category in categories:
        try:
            if category == value:
                return category
        except Exception:
            pass

    return value


def prepare_patient_features(features):
    if not isinstance(features, dict):
        raise ValueError("'features' debe ser un objeto JSON.")

    row = {}

    # Se conserva exactamente el orden y los nombres del entrenamiento.
    for col in top_features:
        value = features.get(col, np.nan)

        if is_missing(value) or value == "":
            row[col] = np.nan
            continue

        if col in numeric_cols:
            if isinstance(value, str):
                value = value.strip().replace(",", ".")
            try:
                row[col] = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"La variable numérica '{col}' recibió un valor "
                    f"no válido: {value!r}"
                )

        elif col in categorical_cols:
            row[col] = normalize_categorical_value(col, value)

        else:
            row[col] = value

    return pd.DataFrame([row], columns=top_features)


# ============================================================
# FRONTEND
# ============================================================
@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


# ============================================================
# HEALTH CHECK
# ============================================================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": model_name,
        "version": calculator.get("version", "4.0"),
        "scenario": scenario,
        "calibration": calculator.get("calibration"),
        "calibrated": calculator.get("calibrated", False),
        "numberOfFeatures": len(top_features),
        "ensemble": True,
        "weightModelA": DEFAULT_WEIGHT_MODEL_A,
        "weightModelB": DEFAULT_WEIGHT_MODEL_B,
        "numberOfPatients": calculator.get("n_patients"),
        "numberOfSamples": calculator.get("n_samples")
    })


# ============================================================
# CONFIGURACIÓN INICIAL PARA EL FRONTEND
# ============================================================
@app.route("/api/config", methods=["GET"])
def config():
    return jsonify({
        "model": model_name,
        "version": calculator.get("version", "4.0"),
        "scenario": scenario,
        "threshold": threshold,
        "baseProbability": base_probability,
        "basePrevalence": base_probability,
        "top_features": top_features,
        "model_A_feature": model_A_feature,
        "weightModelA": DEFAULT_WEIGHT_MODEL_A,
        "weightModelB": DEFAULT_WEIGHT_MODEL_B
    })


# ============================================================
# PREDICCIÓN DE RIESGO DE IVU
# ============================================================
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "El cuerpo de la solicitud debe ser JSON válido."}), 400
        if "features" not in data or not isinstance(data["features"], dict):
            return jsonify({"error": "Falta el objeto 'features' o no es válido."}), 400

        # El peso A llega como porcentaje (0-100). El peso B es siempre su complemento.
        raw_weight_A = data.get("weightModelA", DEFAULT_WEIGHT_MODEL_A * 100)
        try:
            weight_A_pct = float(raw_weight_A)
        except (TypeError, ValueError):
            raise ValueError("El peso del Modelo A debe ser numérico.")
        if not np.isfinite(weight_A_pct) or not 0 <= weight_A_pct <= 100:
            raise ValueError("El peso del Modelo A debe estar entre 0 y 100.")

        # Si la historia basal se marca NO, el Modelo A no participa:
        # peso A = 0% y peso B = 100%, independientemente del valor enviado.
        history_value = data["features"].get(model_A_feature, np.nan)
        history_text = str(history_value).strip().casefold()
        history_is_no = history_text in {"no", "n", "0", "false"}
        if history_is_no:
            weight_A_pct = 0.0

        weight_A = weight_A_pct / 100.0
        weight_B = 1.0 - weight_A

        # Modelo B: todos los predictores clínicos, sin la historia de IVU.
        X_B = prepare_patient_features(data["features"])
        p_B = float(model.predict_proba(X_B)[0, list(model.classes_).index(1)])

        # Modelo A: únicamente historia_ivu_ultima_visita.
        if is_missing(history_value) or history_value == "":
            history_value = np.nan
        X_A = pd.DataFrame([{model_A_feature: history_value}], columns=[model_A_feature])
        p_A = float(model_A.predict_proba(X_A)[0, list(model_A.classes_).index(1)])

        probability = weight_A * p_A + weight_B * p_B
        if not np.isfinite([p_A, p_B, probability]).all():
            raise RuntimeError("Uno de los modelos devolvió una probabilidad no válida.")

        if probability >= threshold:
            risk = "Riesgo alto"
        elif probability >= threshold * 0.6:
            risk = "Riesgo moderado"
        else:
            risk = "Riesgo bajo"

        return jsonify({
            "model": "Ensemble Modelo A + Modelo B",
            "version": calculator.get("version", "4.0"),
            "scenario": scenario,
            "baselineProbability": base_probability,
            "basePrevalence": base_probability,
            "probability": probability,
            "probabilityPercent": round(probability * 100, 2),
            "probabilityModelA": p_A,
            "probabilityModelB": p_B,
            "weightModelA": round(weight_A * 100, 2),
            "weightModelB": round(weight_B * 100, 2),
            "threshold": threshold,
            "riskState": risk
        })

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        app.logger.exception("Error en /api/predict")
        return jsonify({"error": str(e)}), 500


# ============================================================
# EJECUCIÓN
# ============================================================
if __name__ == "__main__": 
    app.run(
        host="192.168.1.71", #nidtec,
        #host="127.0.0.1",
        port=int(os.environ.get("PORT", 8000)),
        debug=False
    )
