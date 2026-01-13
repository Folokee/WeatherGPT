"""
Training script for temperature and ET0 forecasting model.
This script loads the weather data, prepares features, trains an LSTM model,
and saves it for later use in predictions.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import json
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class WeatherForecaster:
    def __init__(self, lookback_days=30):
        self.lookback_days = lookback_days
        self.scaler_features = StandardScaler()
        self.scaler_temp = StandardScaler()
        self.scaler_et0 = StandardScaler()
        self.model = None
        self.feature_columns = None
        
    def load_and_prepare_data(self, csv_path):
        """Load and prepare data from CSV file."""
        print("Loading data...")
        df = pd.read_csv(csv_path)
        
        # Convert time to datetime
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time')
        
        # Select features (excluding time, sunrise, sunset, and targets)
        self.feature_columns = [
            'weathercode (wmo code)',
            'temperature_2m_max (°C)',
            'temperature_2m_min (°C)',
            'apparent_temperature_max (°C)',
            'apparent_temperature_min (°C)',
            'apparent_temperature_mean (°C)',
            'precipitation_sum (mm)',
            'rain_sum (mm)',
            'snowfall_sum (cm)',
            'precipitation_hours (h)',
            'windspeed_10m_max (km/h)',
            'windgusts_10m_max (km/h)',
            'winddirection_10m_dominant (°)',
            'shortwave_radiation_sum (MJ/m²)'
        ]
        
        # Target variables
        self.target_temp = 'temperature_2m_mean (°C)'
        self.target_et0 = 'et0_fao_evapotranspiration (mm)'
        
        print(f"Total records: {len(df)}")
        return df
    
    def create_sequences(self, features, temp_target, et0_target):
        """Create sequences for LSTM training."""
        X, y_temp, y_et0 = [], [], []
        
        for i in range(len(features) - self.lookback_days):
            X.append(features[i:i + self.lookback_days])
            y_temp.append(temp_target[i + self.lookback_days])
            y_et0.append(et0_target[i + self.lookback_days])
        
        return np.array(X), np.array(y_temp), np.array(y_et0)
    
    def build_model(self, input_shape):
        """Build LSTM model for multi-output forecasting."""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(2)  # Output: [temperature, et0]
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, csv_path, epochs=100, batch_size=32):
        """Train the forecasting model."""
        # Load data
        df = self.load_and_prepare_data(csv_path)
        
        # Prepare features and targets
        features = df[self.feature_columns].values
        temp_target = df[self.target_temp].values
        et0_target = df[self.target_et0].values
        
        # Scale features
        features_scaled = self.scaler_features.fit_transform(features)
        temp_scaled = self.scaler_temp.fit_transform(temp_target.reshape(-1, 1)).flatten()
        et0_scaled = self.scaler_et0.fit_transform(et0_target.reshape(-1, 1)).flatten()
        
        # Create sequences
        print("Creating sequences...")
        X, y_temp, y_et0 = self.create_sequences(features_scaled, temp_scaled, et0_scaled)
        
        # Combine targets
        y = np.column_stack([y_temp, y_et0])
        
        print(f"Sequence shape: {X.shape}, Target shape: {y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Build model
        print("Building model...")
        self.model = self.build_model((self.lookback_days, len(self.feature_columns)))
        print(self.model.summary())
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        checkpoint = ModelCheckpoint(
            'models/best_model.keras',
            monitor='val_loss',
            save_best_only=True
        )
        
        # Train
        print("Training model...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, checkpoint],
            verbose=1
        )
        
        # Evaluate
        print("\nEvaluating model...")
        test_loss, test_mae = self.model.evaluate(X_test, y_test)
        print(f"Test Loss: {test_loss:.4f}, Test MAE: {test_mae:.4f}")
        
        return history
    
    def save(self, model_dir='models'):
        """Save model and scalers."""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        self.model.save(f'{model_dir}/weather_forecaster.keras')
        
        # Save scalers
        joblib.dump(self.scaler_features, f'{model_dir}/scaler_features.pkl')
        joblib.dump(self.scaler_temp, f'{model_dir}/scaler_temp.pkl')
        joblib.dump(self.scaler_et0, f'{model_dir}/scaler_et0.pkl')
        
        # Save metadata
        metadata = {
            'lookback_days': self.lookback_days,
            'feature_columns': self.feature_columns,
            'target_temp': self.target_temp,
            'target_et0': self.target_et0
        }
        
        with open(f'{model_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to {model_dir}/")
    
    def load(self, model_dir='models'):
        """Load model and scalers."""
        # Load model
        self.model = keras.models.load_model(f'{model_dir}/weather_forecaster.keras')
        
        # Load scalers
        self.scaler_features = joblib.load(f'{model_dir}/scaler_features.pkl')
        self.scaler_temp = joblib.load(f'{model_dir}/scaler_temp.pkl')
        self.scaler_et0 = joblib.load(f'{model_dir}/scaler_et0.pkl')
        
        # Load metadata
        with open(f'{model_dir}/metadata.json', 'r') as f:
            metadata = json.load(f)
            self.lookback_days = metadata['lookback_days']
            self.feature_columns = metadata['feature_columns']
            self.target_temp = metadata.get('target_temp')
            self.target_et0 = metadata.get('target_et0')
        
        print("Model loaded successfully!")
    
    def predict(self, recent_data, forecast_days=7):
        """
        Make predictions for future days.
        
        Args:
            recent_data: DataFrame with last 'lookback_days' of weather data
            forecast_days: Number of days to forecast
        
        Returns:
            Dictionary with temperature and et0 predictions
        """
        predictions = {
            'temperature': [],
            'et0': []
        }
        
        # Prepare initial sequence
        features = recent_data[self.feature_columns].values
        if len(features) < self.lookback_days:
            raise ValueError(f"Need at least {self.lookback_days} days of data")
        
        # Take last lookback_days
        features = features[-self.lookback_days:]
        features_scaled = self.scaler_features.transform(features)
        
        # Make predictions iteratively
        current_sequence = features_scaled.copy()
        
        for _ in range(forecast_days):
            # Prepare input
            X_pred = current_sequence.reshape(1, self.lookback_days, len(self.feature_columns))
            
            # Predict
            pred_scaled = self.model.predict(X_pred, verbose=0)[0]
            
            # Inverse transform
            temp_pred = self.scaler_temp.inverse_transform([[pred_scaled[0]]])[0][0]
            et0_pred = self.scaler_et0.inverse_transform([[pred_scaled[1]]])[0][0]
            
            predictions['temperature'].append(float(temp_pred))
            predictions['et0'].append(float(et0_pred))
            
            # Update sequence (shift and add predicted values)
            # For simplicity, we use the last feature values with updated predictions
            # In production, you might want a more sophisticated approach
            current_sequence = np.roll(current_sequence, -1, axis=0)
        
        return predictions


if __name__ == "__main__":
    # Initialize forecaster
    forecaster = WeatherForecaster(lookback_days=30)
    
    # Train model
    print("="*60)
    print("Starting Weather Forecasting Model Training")
    print("="*60)
    
    history = forecaster.train(
        csv_path='Algiers_Weather_Data.csv.csv',
        epochs=100,
        batch_size=32
    )
    
    # Save model
    forecaster.save()
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("Model saved to 'models/' directory")
    print("="*60)
