"""
Model Training & Management Script
Run this ONCE to train and save all AI models
Then load them instantly for demos
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import pickle
from datetime import datetime
import yfinance as yf

from backend.lstm_predictor import StockPriceLSTM
from backend.ensemble_predictor import EnsembleStockPredictor
from backend.rl_portfolio_optimizer import RLPortfolioOptimizer


class ModelManager:
    """
    Manages training, saving, and loading of AI models
    """

    def __init__(self, models_dir='trained_models'):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

    def train_all_models(self, symbols=None, epochs_lstm=20, rl_timesteps=10000):
        """
        Train all AI models on multiple stocks and save them

        Run this ONCE, then load models instantly
        """
        print("\n" + "=" * 70)
        print("🎓 TRAINING ALL AI MODELS (Run Once, Use Forever)")
        print("=" * 70)

        if symbols is None:
            symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA',
                       'META', 'TSLA', 'JPM', 'V', 'WMT']

        print(f"\n📊 Will train models for {len(symbols)} stocks")
        print(f"   LSTM epochs: {epochs_lstm}")
        print(f"   RL timesteps: {rl_timesteps}")

        # Fetch data for all stocks
        print("\n📡 Fetching historical data...")
        all_stock_data = {}

        for symbol in symbols:
            try:
                print(f"   Fetching {symbol}...")
                ticker = yf.Ticker(symbol)
                data = ticker.history(period="2y")

                if len(data) > 100:
                    all_stock_data[symbol] = data
                    print(f"      ✅ {len(data)} days")
                else:
                    print(f"      ⚠️ Insufficient data")
            except Exception as e:
                print(f"      ❌ Failed: {e}")

        print(f"\n✅ Loaded data for {len(all_stock_data)} stocks")

        # Train models for each stock
        trained_models = {}

        for i, (symbol, data) in enumerate(all_stock_data.items(), 1):
            print(f"\n{'=' * 70}")
            print(f"[{i}/{len(all_stock_data)}] TRAINING MODELS FOR {symbol}")
            print(f"{'=' * 70}")

            stock_models = {}

            # Train LSTM
            print(f"\n🧠 Training LSTM Neural Network...")
            try:
                lstm = StockPriceLSTM(sequence_length=60)
                lstm.train(data, epochs=epochs_lstm, batch_size=32)

                # Test predictions
                predictions = lstm.predict_next_days(data, n_days=7)
                confidence = lstm.calculate_confidence(data)

                stock_models['lstm'] = lstm
                stock_models['lstm_test_predictions'] = predictions
                stock_models['lstm_confidence'] = confidence

                print(f"✅ LSTM trained (confidence: {confidence * 100:.1f}%)")

                # Save LSTM
                lstm_path = os.path.join(self.models_dir, f'{symbol}_lstm.h5')
                lstm.save_model(lstm_path)

            except Exception as e:
                print(f"❌ LSTM failed: {e}")
                stock_models['lstm'] = None

            # Train Ensemble
            print(f"\n🎯 Training Ensemble ML...")
            try:
                ensemble = EnsembleStockPredictor()
                scores = ensemble.train(data, target_days=1)

                # Test predictions
                predictions, confidence = ensemble.predict(data, days_ahead=7)

                stock_models['ensemble'] = ensemble
                stock_models['ensemble_test_predictions'] = predictions
                stock_models['ensemble_confidence'] = confidence

                print(f"✅ Ensemble trained (confidence: {confidence * 100:.1f}%)")

                # Save Ensemble
                ensemble_path = os.path.join(self.models_dir, f'{symbol}_ensemble.pkl')
                ensemble.save_models(ensemble_path)

            except Exception as e:
                print(f"❌ Ensemble failed: {e}")
                stock_models['ensemble'] = None

            # Store metadata
            stock_models['symbol'] = symbol
            stock_models['data_points'] = len(data)
            stock_models['trained_at'] = datetime.now()
            stock_models['last_price'] = data['Close'].iloc[-1]

            trained_models[symbol] = stock_models

        # Train single RL agent on combined data
        print(f"\n{'=' * 70}")
        print("🎮 TRAINING REINFORCEMENT LEARNING AGENT")
        print(f"{'=' * 70}")

        try:
            # Use AAPL data for RL (or combine multiple)
            rl_data = all_stock_data['AAPL'] if 'AAPL' in all_stock_data else list(all_stock_data.values())[0]

            rl_agent = RLPortfolioOptimizer(algorithm='PPO')
            rl_agent.train(rl_data, total_timesteps=rl_timesteps, initial_balance=50000)

            # Test
            results = rl_agent.optimize_portfolio(rl_data, initial_balance=50000)

            print(f"✅ RL Agent trained (return: {results['profit_pct']:+.2f}%)")

            # Save RL
            rl_path = os.path.join(self.models_dir, 'rl_agent')
            rl_agent.save_agent(rl_path)

            trained_models['rl_agent'] = {
                'agent': rl_agent,
                'test_return': results['profit_pct']
            }

        except Exception as e:
            print(f"❌ RL training failed: {e}")
            trained_models['rl_agent'] = None

        # Save metadata
        metadata = {
            'trained_at': datetime.now(),
            'symbols': list(trained_models.keys()),
            'lstm_epochs': epochs_lstm,
            'rl_timesteps': rl_timesteps,
            'models': {
                symbol: {
                    'has_lstm': models.get('lstm') is not None,
                    'has_ensemble': models.get('ensemble') is not None,
                    'lstm_confidence': models.get('lstm_confidence', 0),
                    'ensemble_confidence': models.get('ensemble_confidence', 0),
                    'last_price': models.get('last_price', 0)
                }
                for symbol, models in trained_models.items()
                if symbol != 'rl_agent'
            }
        }

        metadata_path = os.path.join(self.models_dir, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)

        print(f"\n{'=' * 70}")
        print("🎉 ALL MODELS TRAINED AND SAVED!")
        print(f"{'=' * 70}")
        print(f"\n📁 Models saved to: {self.models_dir}/")
        print(f"   Total models: {len(trained_models)}")
        print(f"   LSTM models: {sum(1 for m in trained_models.values() if isinstance(m, dict) and m.get('lstm'))}")
        print(
            f"   Ensemble models: {sum(1 for m in trained_models.values() if isinstance(m, dict) and m.get('ensemble'))}")

        return trained_models, metadata

    def load_all_models(self):
        """
        Load all pre-trained models instantly

        Use this in the dashboard for instant results
        """
        print("\n🔄 Loading pre-trained AI models...")

        # Check if models exist
        metadata_path = os.path.join(self.models_dir, 'metadata.pkl')

        if not os.path.exists(metadata_path):
            print("❌ No trained models found!")
            print(f"   Run train_and_save_models.py first to train models")
            return None

        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)

        print(f"✅ Found models trained at: {metadata['trained_at']}")
        print(f"   Symbols: {', '.join(metadata['symbols'])}")

        loaded_models = {}

        # Load each stock's models
        for symbol, info in metadata['models'].items():
            stock_models = {'symbol': symbol}

            # Load LSTM
            if info['has_lstm']:
                try:
                    lstm_path = os.path.join(self.models_dir, f'{symbol}_lstm.h5')
                    lstm = StockPriceLSTM()
                    lstm.load_model(lstm_path)
                    stock_models['lstm'] = lstm
                    stock_models['lstm_confidence'] = info['lstm_confidence']
                    print(f"   ✅ {symbol} LSTM loaded")
                except Exception as e:
                    print(f"   ⚠️ {symbol} LSTM failed to load: {e}")

            # Load Ensemble
            if info['has_ensemble']:
                try:
                    ensemble_path = os.path.join(self.models_dir, f'{symbol}_ensemble.pkl')
                    ensemble = EnsembleStockPredictor()
                    ensemble.load_models(ensemble_path)
                    stock_models['ensemble'] = ensemble
                    stock_models['ensemble_confidence'] = info['ensemble_confidence']
                    print(f"   ✅ {symbol} Ensemble loaded")
                except Exception as e:
                    print(f"   ⚠️ {symbol} Ensemble failed to load: {e}")

            stock_models['last_price'] = info['last_price']
            loaded_models[symbol] = stock_models

        # Load RL agent
        try:
            rl_path = os.path.join(self.models_dir, 'rl_agent')
            if os.path.exists(rl_path + '.zip'):
                rl_agent = RLPortfolioOptimizer()
                rl_agent.load_agent(rl_path)
                loaded_models['rl_agent'] = {'agent': rl_agent}
                print(f"   ✅ RL Agent loaded")
        except Exception as e:
            print(f"   ⚠️ RL Agent failed to load: {e}")

        print(f"\n✅ Loaded {len(loaded_models)} models successfully")

        return loaded_models, metadata

    def get_quick_predictions(self, loaded_models, stock_data):
        """
        Get predictions from pre-trained models instantly

        No training needed - just inference!
        """
        print("\n🚀 Generating predictions from pre-trained models...")

        predictions = {}

        for symbol, models in loaded_models.items():
            if symbol == 'rl_agent':
                continue

            symbol_data = stock_data[stock_data['Symbol'] == symbol]

            if len(symbol_data) < 60:
                continue

            symbol_preds = {'symbol': symbol}

            # LSTM prediction
            if 'lstm' in models and models['lstm'] is not None:
                try:
                    lstm_pred = models['lstm'].predict_next_days(symbol_data, n_days=7)
                    symbol_preds['lstm_predictions'] = lstm_pred
                    symbol_preds['lstm_confidence'] = models.get('lstm_confidence', 0)
                except:
                    pass

            # Ensemble prediction
            if 'ensemble' in models and models['ensemble'] is not None:
                try:
                    ens_pred, ens_conf = models['ensemble'].predict(symbol_data, days_ahead=7)
                    symbol_preds['ensemble_predictions'] = ens_pred
                    symbol_preds['ensemble_confidence'] = ens_conf
                except:
                    pass

            if 'lstm_predictions' in symbol_preds or 'ensemble_predictions' in symbol_preds:
                symbol_preds['current_price'] = symbol_data['Close'].iloc[-1]
                predictions[symbol] = symbol_preds

        print(f"✅ Generated predictions for {len(predictions)} stocks instantly!")

        return predictions


def main():
    """
    Main training script - Run this once to train all models
    """
    print("\n" + "=" * 70)
    print("🎓 AI MODEL TRAINING SCRIPT")
    print("=" * 70)
    print("""
This script will:
1. Download 2 years of data for 10 stocks
2. Train LSTM neural networks for each stock
3. Train Ensemble ML models for each stock
4. Train one RL agent
5. Save all models to disk

This takes 10-15 minutes but only needs to be done ONCE.
After training, models load instantly for demos.

Continue? (Press Enter to start, Ctrl+C to cancel)
    """)

    input()

    manager = ModelManager(models_dir='trained_models')

    # Train with reasonable settings
    trained_models, metadata = manager.train_all_models(
        symbols=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'JPM'],
        epochs_lstm=20,  # Good accuracy
        rl_timesteps=10000  # Reasonable training
    )

    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"""
Models saved to: trained_models/

To use in dashboard:
1. Models will load instantly (no training needed)
2. Dashboard will detect pre-trained models
3. Predictions happen in seconds, not minutes

Next steps:
- Run dashboard: streamlit run dashboard/dashboard.py
- Models will auto-load if available
- Click "Use Pre-Trained Models" option
    """)


if __name__ == "__main__":
    main()