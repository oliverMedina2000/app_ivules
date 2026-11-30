from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ============================================
# CORS
# ============================================
# Habilita CORS para que el index.html pueda llamar a /api/config y
# /api/predict aunque se abra desde otro origen (por ejemplo file://
# o un servidor estático distinto al de Flask).
CORS(app)

# ============================================
# Cargar calculadora
# ============================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

calculator = joblib.load(
    os.path.join(BASE_DIR, "risk_calculator.joblib")
)

model = calculator["model"]
preprocessor = calculator["preprocessor"]
def normalize_categorical_values(patient):

    patient = patient.copy()

    # Obtener las columnas categóricas
    cat_cols = next(
        cols
        for name, transformer, cols in preprocessor.transformers_
        if name == "cat"
    )

    # Obtener categorías aprendidas por OneHotEncoder
    encoder = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )

    # Normalizar respetando las categorías originales
    for col, categories in zip(cat_cols, encoder.categories_):

        value = patient.get(col)

        if isinstance(value, str):

            for category in categories:

                if str(category).strip().casefold() == value.strip().casefold():

                    patient[col] = category
                    break

    return patient

top_features = calculator["top_features"]
base_probability = calculator["base_probability"]
threshold = calculator["threshold"]


# ============================================
# Inicio
# ============================================
# Sirve el index.html directamente desde Flask. Así el front y el back
# comparten el mismo origen y las rutas /api/... funcionan sin CORS,
# aunque igual queda habilitado arriba por si lo abres de otra forma.




@app.route("/")
def home():

    return send_from_directory(BASE_DIR, "index.html")


# ============================================
# Configuración inicial
# ============================================

@app.route("/api/config", methods=["GET"])
def config():

    return jsonify({

        "threshold": threshold,

        "baseProbability": base_probability,

        "top_features": top_features

    })


# ============================================
# Predicción
# ============================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if "features" not in data:

            return jsonify({
                "error": "Missing features"
            }), 400

        patient = data["features"]
        patient = normalize_categorical_values(patient)

        X = pd.DataFrame([patient])

        X = X[top_features]

        X_trans = preprocessor.transform(X)

        probability = float(
            model.predict_proba(X_trans)[0,1]
        )

        if probability >= threshold:

            risk = "Riesgo alto"

        elif probability >= threshold*0.6:

            risk = "Riesgo moderado"

        else:

            risk = "Riesgo bajo"

        return jsonify({

            "baselineProbability": base_probability,

            "probability": probability,

            "riskState": risk

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }),500


if __name__ == "__main__":

    app.run(
        host="192.168.1.71",
        port=8000,
        debug=False
    )
