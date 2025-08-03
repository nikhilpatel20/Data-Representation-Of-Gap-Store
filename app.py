
from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# TRAIN DUMMY MODELS IF MISSING

def train_and_save_models(models_dir="gap_ml_models"):
    os.makedirs(models_dir, exist_ok=True)

    def save_model(filename, features, scaler, model):
        with open(os.path.join(models_dir, filename), "wb") as f:
            pickle.dump({"features": features, "scaler": scaler, "model": model}, f)

    if not os.path.exists(os.path.join(models_dir, "customer_segmentation.pkl")):
        df = pd.DataFrame({
            "Age": [25, 30, 35, 40, 28, 50],
            "Amount_sum": [5000, 7000, 2000, 12000, 3000, 15000],
            "Amount_mean": [1200, 1400, 800, 3000, 1000, 3500],
            "Amount_count": [5, 6, 3, 8, 2, 10]
        })
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df)
        model = KMeans(n_clusters=4, random_state=42)
        model.fit(X_scaled)
        save_model("customer_segmentation.pkl",
                   ["Age", "Amount_sum", "Amount_mean", "Amount_count"],
                   scaler, model)

    if not os.path.exists(os.path.join(models_dir, "amount_prediction.pkl")):
        df = pd.DataFrame({
            "Age": [25, 30, 22, 35, 28],
            "Qty": [1, 2, 1, 3, 1],
            "Gender_encoded": [1, 0, 1, 0, 1],
            "Month": [6, 7, 5, 8, 9],
            "Amount": [1500, 2000, 800, 5000, 3000]
        })
        X = df[["Age", "Qty", "Gender_encoded", "Month"]]
        y = df["Amount"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LinearRegression()
        model.fit(X_scaled, y)
        save_model("amount_prediction.pkl",
                   ["Age", "Qty", "Gender_encoded", "Month"],
                   scaler, model)

    if not os.path.exists(os.path.join(models_dir, "status_prediction.pkl")):
        df = pd.DataFrame({
            "Amount": [1200, 3000, 1500, 5000, 2000],
            "Age": [30, 25, 28, 40, 35],
            "Qty": [1, 2, 1, 3, 2],
            "Channel__encoded": [0, 1, 0, 1, 0],
            "Status": [1, 0, 1, 2, 3]
        })
        X = df[["Amount", "Age", "Qty", "Channel__encoded"]]
        y = df["Status"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=200)
        model.fit(X_scaled, y)
        save_model("status_prediction.pkl",
                   ["Amount", "Age", "Qty", "Channel__encoded"],
                   scaler, model)

    if not os.path.exists(os.path.join(models_dir, "category_prediction.pkl")):
        df = pd.DataFrame({
            "Age": [25, 30, 22, 35, 28],
            "Gender_encoded": [1, 0, 1, 0, 1],
            "Amount": [1500, 2000, 800, 5000, 3000],
            "Category": [0, 1, 2, 3, 4]
        })
        X = df[["Age", "Gender_encoded", "Amount"]]
        y = df["Category"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=200)
        model.fit(X_scaled, y)
        save_model("category_prediction.pkl",
                   ["Age", "Gender_encoded", "Amount"],
                   scaler, model)

train_and_save_models()


# MODEL DEPLOYMENT CLASS

class GapModelDeployment:
    def __init__(self, models_dir='gap_ml_models'):
        self.models_dir = models_dir
        self.models = {}
        self.load_all_models()

    def load_all_models(self):
        model_files = [f for f in os.listdir(self.models_dir) if f.endswith('.pkl')]
        for file in model_files:
            model_type = file.replace('.pkl', '')
            with open(os.path.join(self.models_dir, file), 'rb') as f:
                self.models[model_type] = pickle.load(f)

    def _prepare_features(self, model_info, input_data):
        features = model_info['features']
        scaler = model_info.get('scaler')
        feature_vector = [float(input_data.get(f, 0)) for f in features]
        feature_vector = np.array(feature_vector).reshape(1, -1)
        if scaler:
            feature_vector = scaler.transform(feature_vector)
        return feature_vector

    def predict_customer_segment(self, data):
        model_info = self.models.get('customer_segmentation')
        X = self._prepare_features(model_info, data)
        seg = model_info['model'].predict(X)[0]
        names = {0: "Budget Conscious", 1: "Premium Customer", 2: "Regular Shopper", 3: "High Value Customer"}
        return {"segment_id": int(seg), "segment_name": names.get(seg, f"Segment {seg}")}

    def predict_order_amount(self, data):
        model_info = self.models.get('amount_prediction')
        X = self._prepare_features(model_info, data)
        amount = model_info['model'].predict(X)[0]
        return {"predicted_amount": round(float(amount), 2)}

    def predict_order_status(self, data):
        model_info = self.models.get('status_prediction')
        X = self._prepare_features(model_info, data)
        pred = model_info['model'].predict(X)[0]
        return {"predicted_status": int(pred)}

    def predict_category_preference(self, data):
        model_info = self.models.get('category_prediction')
        X = self._prepare_features(model_info, data)
        pred = model_info['model'].predict(X)[0]
        names = {0: "Kurta", 1: "Set", 2: "Dress", 3: "Top", 4: "Bottom"}
        return {"predicted_category": names.get(pred, f"Category {pred}")}


# FLASK APP

app = Flask(__name__)
deployment = GapModelDeployment()

# Homepage with HTML, CSS, JS
@app.route('/')
def index():
    return render_template_string(open("templates/index.html").read())

# API Endpoints
@app.route('/api/predict/segment', methods=['POST'])
def api_segment():
    data = request.get_json()
    return jsonify(deployment.predict_customer_segment(data))

@app.route('/api/predict/amount', methods=['POST'])
def api_amount():
    data = request.get_json()
    return jsonify(deployment.predict_order_amount(data))

@app.route('/api/predict/status', methods=['POST'])
def api_status():
    data = request.get_json()
    return jsonify(deployment.predict_order_status(data))

@app.route('/api/predict/category', methods=['POST'])
def api_category():
    data = request.get_json()
    return jsonify(deployment.predict_category_preference(data))

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=5000)
