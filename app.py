from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib

# Load model and PCA
model = joblib.load("rf_model_smote_enn.pkl")
pca = joblib.load("pca_model.pkl")

# Column order used during training
expected_columns = [
    'Product Price', 'Quantity', 'Total Purchase Amount', 'Customer Age', 'Returns',
    'Product Category_Books', 'Product Category_Clothing', 'Product Category_Electronics',
    'Product Category_Home', 'Payment Method_Cash', 'Payment Method_Credit Card',
    'Payment Method_Crypto', 'Payment Method_PayPal', 'Gender_Female', 'Gender_Male'
]

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    input_data = [data[col] for col in expected_columns]
    input_np = np.array(input_data).reshape(1, -1)
    input_pca = pca.transform(input_np)

    prediction = model.predict(input_pca)[0]
    probability = model.predict_proba(input_pca)[0][1]

    return jsonify({
        "prediction": int(prediction),
        "probability": round(probability * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
