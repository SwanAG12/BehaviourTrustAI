"""
LSTM-Based Stock Price Prediction - FIXED VERSION
REAL Deep Learning with Neural Networks
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
import pickle
import warnings
warnings.filterwarnings('ignore')


class StockPriceLSTM:
    """Deep Learning LSTM model for stock price prediction"""

    def __init__(self, sequence_length=60):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.is_trained = False

    def create_sequences(self, data):
        """Create sequences for LSTM training"""
        X, y = [], []

        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i, 0])
            y.append(data[i, 0])

        return np.array(X), np.array(y)

    def build_model(self):
        """Build LSTM neural network architecture"""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, 1)),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
        self.model = model
        return model

    def train(self, stock_data, epochs=50, batch_size=32, validation_split=0.2):
        """Train LSTM model on historical stock data"""
        print(f"\n🧠 Training LSTM Neural Network for stock prediction...")
        print(f"   Data points: {len(stock_data)}")
        print(f"   Sequence length: {self.sequence_length}")

        # Extract close prices
        if isinstance(stock_data, pd.DataFrame):
            prices = stock_data['Close'].values.reshape(-1, 1)
        else:
            prices = stock_data.reshape(-1, 1)

        # Normalize data
        scaled_data = self.scaler.fit_transform(prices)

        # Create sequences
        X, y = self.create_sequences(scaled_data)

        # Reshape for LSTM
        X = X.reshape((X.shape[0], X.shape[1], 1))

        print(f"   Training samples: {len(X)}")
        print(f"   Input shape: {X.shape}")

        # Build model
        if self.model is None:
            self.build_model()

        # Early stopping
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        # Train
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1
        )

        self.is_trained = True

        train_loss = history.history['loss'][-1]
        val_loss = history.history['val_loss'][-1]

        print(f"\n✅ Training complete!")
        print(f"   Final training loss: {train_loss:.6f}")
        print(f"   Final validation loss: {val_loss:.6f}")

        return history

    def predict_next_days(self, stock_data, n_days=7):
        """Predict next N days of stock prices - FIXED"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")

        # Get recent data
        if isinstance(stock_data, pd.DataFrame):
            recent_data = stock_data['Close'].values[-self.sequence_length:].reshape(-1, 1)
        else:
            recent_data = stock_data[-self.sequence_length:].reshape(-1, 1)

        # Handle insufficient data
        if len(recent_data) < self.sequence_length:
            pad_length = self.sequence_length - len(recent_data)
            padding = np.full((pad_length, 1), recent_data[0] if len(recent_data) > 0 else 0)
            recent_data = np.vstack([padding, recent_data])

        # Scale data
        scaled_data = self.scaler.transform(recent_data)

        predictions = []
        current_sequence = scaled_data.copy()

        # Predict iteratively
        for _ in range(n_days):
            X_pred = current_sequence[-self.sequence_length:].reshape(1, self.sequence_length, 1)
            next_pred = self.model.predict(X_pred, verbose=0)
            predictions.append(next_pred[0, 0])
            current_sequence = np.append(current_sequence, [[next_pred[0, 0]]], axis=0)

        # Inverse transform
        predictions_array = np.array(predictions).reshape(-1, 1)
        predictions_actual = self.scaler.inverse_transform(predictions_array)

        return predictions_actual.flatten()

    def calculate_confidence(self, stock_data):
        """Calculate prediction confidence - FIXED"""
        if not self.is_trained:
            return 0.5

        try:
            if isinstance(stock_data, pd.DataFrame):
                recent = stock_data['Close'].values[-90:].reshape(-1, 1)
            else:
                recent = stock_data[-90:].reshape(-1, 1)

            if len(recent) < self.sequence_length + 10:
                return 0.6

            scaled = self.scaler.transform(recent)
            X_test, y_test = self.create_sequences(scaled)

            if len(X_test) == 0:
                return 0.5

            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
            predictions = self.model.predict(X_test, verbose=0)

            # Calculate MAPE safely
            y_test_safe = np.where(y_test == 0, 1e-6, y_test)
            mape = np.mean(np.abs((y_test_safe - predictions.flatten()) / y_test_safe)) * 100
            confidence = max(0.5, min(0.95, 1 - (mape / 100)))

            return confidence
        except Exception as e:
            print(f"⚠️ Confidence calculation: {e}")
            return 0.6

    def save_model(self, filepath='models/lstm_stock_model.h5'):
        """Save trained model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)

        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)

        print(f"✅ Model saved to {filepath}")

    def load_model(self, filepath='models/lstm_stock_model.h5'):
        """Load trained model"""
        self.model = load_model(filepath)

        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        self.is_trained = True
        print(f"✅ Model loaded from {filepath}")


def train_model_for_stock(stock_symbol, stock_data, epochs=30):
    """Convenience function to train LSTM"""
    print(f"\n{'='*70}")
    print(f"🎯 Training AI Model for {stock_symbol}")
    print(f"{'='*70}")

    model = StockPriceLSTM(sequence_length=60)

    try:
        history = model.train(stock_data, epochs=epochs, batch_size=32)
        predictions = model.predict_next_days(stock_data, n_days=7)
        confidence = model.calculate_confidence(stock_data)

        print(f"\n📊 7-Day Predictions for {stock_symbol}:")
        current_price = stock_data['Close'].iloc[-1] if isinstance(stock_data, pd.DataFrame) else stock_data[-1]

        for i, pred in enumerate(predictions, 1):
            change = ((pred - current_price) / current_price) * 100
            print(f"   Day {i}: ${pred:.2f} ({change:+.2f}%)")

        print(f"\n🎯 Model Confidence: {confidence*100:.1f}%")

        return model

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def quick_demo():
    """Quick demo of LSTM prediction"""
    import yfinance as yf

    print("🎬 LSTM Stock Prediction Demo")
    print("="*70)

    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="2y")

    if data.empty:
        print("❌ Could not fetch data")
        return

    model = train_model_for_stock("AAPL", data, epochs=20)

    if model:
        print("\n✅ Demo complete! Model is ready for integration.")


if __name__ == "__main__":
    quick_demo()