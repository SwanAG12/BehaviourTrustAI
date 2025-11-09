"""
Ensemble Machine Learning Models for Stock Prediction
Combines Random Forest, XGBoost, and Neural Networks
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb
import pickle
import os


class EnsembleStockPredictor:
    """
    Ensemble of multiple ML models for robust predictions

    Models:
    1. Random Forest (tree-based, handles non-linearity)
    2. XGBoost (gradient boosting, high accuracy)
    3. LightGBM (fast gradient boosting)
    4. Neural Network (MLP, learns complex patterns)
    5. Gradient Boosting (ensemble learning)

    Final prediction = weighted average of all models
    """

    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
        self.weights = {
            'random_forest': 0.25,
            'xgboost': 0.25,
            'lightgbm': 0.20,
            'neural_net': 0.15,
            'gradient_boost': 0.15
        }

    def create_features(self, df):
        """
        Engineer features for ML models

        Creates:
        - Technical indicators
        - Lag features
        - Rolling statistics
        - Price momentum
        """
        features = pd.DataFrame(index=df.index)

        # Price-based features
        features['close'] = df['Close']
        features['volume'] = df['Volume'] if 'Volume' in df.columns else 0

        # Returns
        features['returns'] = df['Close'].pct_change()
        features['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))

        # Moving averages
        for window in [5, 10, 20, 50]:
            features[f'ma_{window}'] = df['Close'].rolling(window).mean()
            features[f'std_{window}'] = df['Close'].rolling(window).std()

        # Exponential moving averages
        for span in [12, 26]:
            features[f'ema_{span}'] = df['Close'].ewm(span=span).mean()

        # Momentum indicators
        features['momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
        features['momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
        features['momentum_20'] = df['Close'] / df['Close'].shift(20) - 1

        # Volatility
        features['volatility_10'] = df['Close'].rolling(10).std()
        features['volatility_20'] = df['Close'].rolling(20).std()

        # High-Low range
        if 'High' in df.columns and 'Low' in df.columns:
            features['high_low_range'] = (df['High'] - df['Low']) / df['Close']

        # Lag features (past values)
        for lag in [1, 2, 3, 5, 10]:
            features[f'lag_{lag}'] = df['Close'].shift(lag)

        # Drop NaN
        features = features.fillna(method='bfill').fillna(method='ffill')

        return features

    def prepare_data(self, stock_data, target_days=1):
        """
        Prepare training data

        Args:
            stock_data: Historical stock data
            target_days: Days ahead to predict

        Returns:
            X: Features
            y: Target (future price)
        """
        # Create features
        features = self.create_features(stock_data)

        # Create target (future price)
        target = stock_data['Close'].shift(-target_days)

        # Align features and target
        data = pd.concat([features, target.rename('target')], axis=1)
        data = data.dropna()

        X = data.drop('target', axis=1)
        y = data['target']

        self.feature_names = X.columns.tolist()

        return X, y

    def build_models(self):
        """Initialize all ML models"""

        # 1. Random Forest
        self.models['random_forest'] = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )

        # 2. XGBoost
        self.models['xgboost'] = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )

        # 3. LightGBM
        self.models['lightgbm'] = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )

        # 4. Neural Network
        self.models['neural_net'] = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42,
            early_stopping=True
        )

        # 5. Gradient Boosting
        self.models['gradient_boost'] = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )

        print(f"✅ Built {len(self.models)} ML models")

    def train(self, stock_data, target_days=1, test_size=0.2):
        """
        Train all ensemble models

        Args:
            stock_data: Historical stock data
            target_days: Days ahead to predict
            test_size: Test set proportion

        Returns:
            scores: Performance metrics for each model
        """
        print(f"\n🎯 Training Ensemble ML Models...")
        print(f"   Data points: {len(stock_data)}")

        # Prepare data
        X, y = self.prepare_data(stock_data, target_days)

        print(f"   Features: {len(self.feature_names)}")
        print(f"   Samples: {len(X)}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Build models
        self.build_models()

        # Train each model
        scores = {}

        for name, model in self.models.items():
            print(f"\n   Training {name}...")

            try:
                model.fit(X_train_scaled, y_train)

                # Evaluate
                train_score = model.score(X_train_scaled, y_train)
                test_score = model.score(X_test_scaled, y_test)

                # Predictions
                y_pred = model.predict(X_test_scaled)
                mae = np.mean(np.abs(y_test - y_pred))
                rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

                scores[name] = {
                    'train_r2': train_score,
                    'test_r2': test_score,
                    'mae': mae,
                    'rmse': rmse
                }

                print(f"      Train R²: {train_score:.4f}")
                print(f"      Test R²: {test_score:.4f}")
                print(f"      MAE: ${mae:.2f}")

            except Exception as e:
                print(f"      ⚠️ Failed: {e}")
                scores[name] = None

        self.is_trained = True

        print(f"\n✅ Ensemble training complete!")

        return scores

    def predict(self, stock_data, days_ahead=7):
        """
        Make ensemble predictions

        Args:
            stock_data: Recent historical data
            days_ahead: Number of days to predict

        Returns:
            predictions: Array of predicted prices
            confidence: Prediction confidence (0-1)
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first!")

        predictions_list = []

        for day in range(days_ahead):
            # Create features from current data
            features = self.create_features(stock_data)

            # Get latest features
            latest_features = features.iloc[-1:][self.feature_names]
            latest_scaled = self.scaler.transform(latest_features)

            # Get prediction from each model
            model_predictions = []

            for name, model in self.models.items():
                try:
                    pred = model.predict(latest_scaled)[0]
                    model_predictions.append((name, pred))
                except:
                    continue

            # Weighted average
            if model_predictions:
                weighted_pred = sum(
                    self.weights.get(name, 0.2) * pred
                    for name, pred in model_predictions
                )
                predictions_list.append(weighted_pred)

                # Update stock_data with prediction for next iteration
                new_row = stock_data.iloc[-1:].copy()
                new_row['Close'] = weighted_pred
                stock_data = pd.concat([stock_data, new_row], ignore_index=True)
            else:
                predictions_list.append(stock_data['Close'].iloc[-1])

        predictions = np.array(predictions_list)

        # Calculate confidence based on model agreement
        confidence = self.calculate_confidence(stock_data)

        return predictions, confidence

    def calculate_confidence(self, stock_data):
        """
        Calculate prediction confidence based on model variance

        Lower variance = higher confidence
        """
        if not self.is_trained:
            return 0.5

        try:
            features = self.create_features(stock_data)
            latest_features = features.iloc[-1:][self.feature_names]
            latest_scaled = self.scaler.transform(latest_features)

            # Get predictions from all models
            predictions = []
            for model in self.models.values():
                try:
                    pred = model.predict(latest_scaled)[0]
                    predictions.append(pred)
                except:
                    continue

            if len(predictions) < 2:
                return 0.5

            # Calculate coefficient of variation
            mean_pred = np.mean(predictions)
            std_pred = np.std(predictions)
            cv = std_pred / mean_pred if mean_pred != 0 else 1

            # Convert to confidence (lower CV = higher confidence)
            confidence = max(0.5, 1 - cv * 10)

            return min(confidence, 0.95)

        except:
            return 0.6

    def get_feature_importance(self):
        """Get feature importance from Random Forest"""
        if 'random_forest' not in self.models:
            return None

        model = self.models['random_forest']
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance

    def save_models(self, filepath='models/ensemble_models.pkl'):
        """Save all trained models"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        save_dict = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'weights': self.weights
        }

        with open(filepath, 'wb') as f:
            pickle.dump(save_dict, f)

        print(f"✅ Ensemble models saved to {filepath}")

    def load_models(self, filepath='models/ensemble_models.pkl'):
        """Load trained models"""
        with open(filepath, 'rb') as f:
            save_dict = pickle.load(f)

        self.models = save_dict['models']
        self.scaler = save_dict['scaler']
        self.feature_names = save_dict['feature_names']
        self.weights = save_dict['weights']
        self.is_trained = True

        print(f"✅ Ensemble models loaded from {filepath}")


def quick_demo():
    """Quick demo of ensemble prediction"""
    import yfinance as yf

    print("🎬 Ensemble ML Prediction Demo")
    print("=" * 70)

    # Fetch data
    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="2y")

    if data.empty:
        print("❌ Could not fetch data")
        return

    # Train ensemble
    ensemble = EnsembleStockPredictor()
    scores = ensemble.train(data, target_days=1)

    # Make predictions
    predictions, confidence = ensemble.predict(data, days_ahead=7)

    print(f"\n📊 7-Day Ensemble Predictions:")
    for i, pred in enumerate(predictions, 1):
        print(f"   Day {i}: ${pred:.2f}")

    print(f"\n🎯 Ensemble Confidence: {confidence * 100:.1f}%")

    # Feature importance
    importance = ensemble.get_feature_importance()
    print(f"\n🔝 Top 5 Important Features:")
    print(importance.head())


if __name__ == "__main__":
    quick_demo()