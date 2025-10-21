# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# ==============================
# 1️⃣ Load datasets
# ==============================
def load_datasets():
    reco_path = "recommendation_data.csv"
    prod_path = "production_data.csv"
    
    if not os.path.exists(reco_path) or not os.path.exists(prod_path):
        raise FileNotFoundError("Please make sure both dataset files exist in the same folder.")
    
    recommendation_data = pd.read_csv(reco_path)
    production_data = pd.read_csv(prod_path)
    
    return recommendation_data, production_data

# ==============================
# 2️⃣ Preprocess recommendation dataset
# ==============================
def preprocess_recommendation_data(df):
    df = df.dropna()
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df["label"])
    
    X = df.drop(["label", "label_encoded"], axis=1)
    y = df["label_encoded"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, le, scaler

# ==============================
# 3️⃣ Train model
# ==============================
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Model trained successfully with accuracy: {acc:.2f}")
    print(classification_report(y_test, y_pred))
    
    return model

# ==============================
# 4️⃣ Preprocess production data
# ==============================
def preprocess_production_data(df):
    df = df.fillna(0)
    df_summary = df.groupby(["State_Name", "District_Name", "Crop"]).agg({
        "Area": "sum", "Production": "sum"
    }).reset_index()
    df_summary["Yield"] = df_summary["Production"] / df_summary["Area"]
    df_summary.to_csv("production_summary.csv", index=False)
    return df_summary

# ==============================
# 5️⃣ Save models
# ==============================
def save_models(model, le, scaler):
    os.makedirs("models", exist_ok=True)
    pickle.dump(model, open("models/crop_model.pkl", "wb"))
    pickle.dump(le, open("models/label_encoder.pkl", "wb"))
    pickle.dump(scaler, open("models/scaler.pkl", "wb"))
    print("💾 Models saved successfully in 'models/' folder.")

# ==============================
# 6️⃣ Main function
# ==============================
def main():
    recommendation_data, production_data = load_datasets()
    X, y, le, scaler = preprocess_recommendation_data(recommendation_data)
    model = train_model(X, y)
    save_models(model, le, scaler)
    preprocess_production_data(production_data)
    print("🎉 Training and preprocessing completed successfully!")

if __name__ == "__main__":
    main()
