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

required_keys = ("model", "top_features")
missing_keys = [key for key in required_keys if key not in calculator]
if missing_keys:
    raise RuntimeError(
        f"El artefacto IVULES V4 no contiene las claves requeridas: {missing_keys}"
    )

model = calculator["model"]
top_features = list(calculator["top_features"])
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
        "top_features": top_features
    })


# ============================================================
# PREDICCIÓN DE RIESGO DE IVU
# ============================================================
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "El cuerpo de la solicitud debe ser JSON válido."
            }), 400

        if "features" not in data:
            return jsonify({"error": "Falta el objeto 'features'."}), 400

        X = prepare_patient_features(data["features"])

        # El artefacto ya contiene el preprocesamiento, el sobremuestreo
        # (si corresponde) y el clasificador. No transformar X manualmente.
        probabilities = model.predict_proba(X)

        classes = list(model.classes_)
        if 1 not in classes:
            raise RuntimeError(
                f"No se encontró la clase positiva 1 en model.classes_: {classes}"
            )

        positive_index = classes.index(1)
        probability = float(probabilities[0, positive_index])

        if not np.isfinite(probability):
            raise RuntimeError("El modelo devolvió una probabilidad no válida.")

        if probability >= threshold:
            risk = "Riesgo alto"
        elif probability >= threshold * 0.6:
            risk = "Riesgo moderado"
        else:
            risk = "Riesgo bajo"

        return jsonify({
            "model": model_name,
            "version": calculator.get("version", "4.0"),
            "scenario": scenario,
            "baselineProbability": base_probability,
            "basePrevalence": base_probability,
            "probability": probability,
            "probabilityPercent": round(probability * 100, 2),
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
        host="192.168.1.71",
        port=int(os.environ.get("PORT", 8000)),
        debug=False
    )
