import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

def load_files():
    # Load scalers and feature columns
    with open('scaler_X.pkl', 'rb') as f:
        scaler_X = pickle.load(f)
    with open('scaler_y.pkl', 'rb') as f:
        scaler_y = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feature_columns = pickle.load(f)
    
    # Load model without compiling (fixes 'mse' loss error)
    model = load_model('lstm_model.h5', compile=False)
    
    return scaler_X, scaler_y, feature_columns, model

def preprocess_data_for_plot(csv_path, scaler_X, scaler_y, feature_columns):
    df = pd.read_csv(csv_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    if 'flight' in df.columns:
        df = df.drop(columns=['flight'])

    # Encode stops
    df['stops'] = df['stops'].map({'zero': 0, 'one': 1, 'two_or_more': 2})

    # Convert to float
    df['duration'] = df['duration'].astype(float)
    df['days_left'] = df['days_left'].astype(float)
    df['price'] = df['price'].astype(float)

    # One-hot encode
    categorical_cols = ['airline', 'source_city', 'departure_time', 'arrival_time', 'destination_city', 'class']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

    # Ensure columns match those used during training
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[feature_columns]

    X = df_encoded.values
    y = df['price'].values.reshape(-1, 1)

    # Scale
    X_scaled = scaler_X.transform(X)
    y_scaled = scaler_y.transform(y)

    return X_scaled, y_scaled, y

def plot_predictions(csv_path):
    scaler_X, scaler_y, feature_columns, model = load_files()
    X_scaled, y_scaled, y_actual = preprocess_data_for_plot(csv_path, scaler_X, scaler_y, feature_columns)

    # Reshape input for LSTM
    X_scaled_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
    
    # Predict
    y_pred_scaled = model.predict(X_scaled_reshaped)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(y_actual, label='Actual Price', color='blue')
    plt.plot(y_pred, label='Predicted Price', color='orange')
    plt.xlabel("Sample")
    plt.ylabel("Flight Price")
    plt.title("Actual vs Predicted Flight Prices")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_predictions("Clean_Dataset.csv")
