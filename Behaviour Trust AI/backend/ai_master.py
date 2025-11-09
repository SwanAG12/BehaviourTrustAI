"""
Master AI Integration Module
Combines LSTM, Ensemble, and RL for complete AI system
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import all AI modules
try:
    from .lstm_predictor import StockPriceLSTM

    LSTM_AVAILABLE = True
except:
    LSTM_AVAILABLE = False
    print("⚠️ LSTM not available")

try:
    from .ensemble_predictor import EnsembleStockPredictor

    ENSEMBLE_AVAILABLE = True
except:
    ENSEMBLE_AVAILABLE = False
    print("⚠️ Ensemble not available")

try:
    from .rl_portfolio_optimizer import RLPortfolioOptimizer

    RL_AVAILABLE = True
except:
    RL_AVAILABLE = False
    print("⚠️ RL not available")


class MasterAISystem:
    """
    Complete AI System combining all techniques

    Components:
    1. LSTM - Deep learning price prediction
    2. Ensemble - Multiple ML models
    3. RL - Portfolio optimization
    """

    def __init__(self):
        self.lstm = None
        self.ensemble = None
        self.rl_agent = None

        self.components_status = {
            'lstm': LSTM_AVAILABLE,
            'ensemble': ENSEMBLE_AVAILABLE,
            'rl': RL_AVAILABLE
        }

    def initialize_all(self):
        """Initialize all AI components"""
        print("\n" + "=" * 70)
        print("🚀 Initializing Complete AI System")
        print("=" * 70)

        if LSTM_AVAILABLE:
            self.lstm = StockPriceLSTM(sequence_length=60)
            print("✅ LSTM Neural Network ready")

        if ENSEMBLE_AVAILABLE:
            self.ensemble = EnsembleStockPredictor()
            print("✅ Ensemble ML Models ready")

        if RL_AVAILABLE:
            self.rl_agent = RLPortfolioOptimizer(algorithm='PPO')
            print("✅ RL Agent ready")

        print("\n" + "=" * 70)
        active = sum(self.components_status.values())
        print(f"📊 Active AI Components: {active}/3")
        print("=" * 70)

    def train_all_models(self, stock_data, epochs_lstm=20, timesteps_rl=10000):
        """
        Train all AI models

        Args:
            stock_data: Historical stock data
            epochs_lstm: LSTM training epochs
            timesteps_rl: RL training timesteps

        Returns:
            training_results: Dict with all training info
        """
        results = {}

        print("\n" + "=" * 70)
        print("🎓 TRAINING ALL AI MODELS")
        print("=" * 70)

        # 1. Train LSTM
        if self.lstm and LSTM_AVAILABLE:
            print("\n[1/3] Training LSTM Deep Learning Model...")
            try:
                history = self.lstm.train(stock_data, epochs=epochs_lstm)
                results['lstm'] = {
                    'status': 'success',
                    'epochs': epochs_lstm,
                    'final_loss': history.history['loss'][-1]
                }
                print("✅ LSTM training complete")
            except Exception as e:
                results['lstm'] = {'status': 'failed', 'error': str(e)}
                print(f"❌ LSTM training failed: {e}")

        # 2. Train Ensemble
        if self.ensemble and ENSEMBLE_AVAILABLE:
            print("\n[2/3] Training Ensemble ML Models...")
            try:
                scores = self.ensemble.train(stock_data)
                results['ensemble'] = {
                    'status': 'success',
                    'models': len(self.ensemble.models),
                    'scores': scores
                }
                print("✅ Ensemble training complete")
            except Exception as e:
                results['ensemble'] = {'status': 'failed', 'error': str(e)}
                print(f"❌ Ensemble training failed: {e}")

        # 3. Train RL
        if self.rl_agent and RL_AVAILABLE:
            print("\n[3/3] Training Reinforcement Learning Agent...")
            try:
                rl_info = self.rl_agent.train(stock_data, total_timesteps=timesteps_rl)
                results['rl'] = {
                    'status': 'success',
                    'timesteps': timesteps_rl,
                    'algorithm': rl_info['algorithm']
                }
                print("✅ RL training complete")
            except Exception as e:
                results['rl'] = {'status': 'failed', 'error': str(e)}
                print(f"❌ RL training failed: {e}")

        print("\n" + "=" * 70)
        print("🎉 ALL AI MODELS TRAINED!")
        print("=" * 70)

        return results

    def get_comprehensive_prediction(self, stock_data, days_ahead=7):
        """
        Get predictions from all AI models

        Returns:
            comprehensive_results: Dict with all predictions
        """
        results = {
            'lstm_predictions': None,
            'ensemble_predictions': None,
            'rl_recommendation': None,
            'consensus_prediction': None,
            'confidence': 0.0
        }

        predictions_list = []
        confidences = []

        # 1. LSTM Prediction
        if self.lstm and self.lstm.is_trained:
            try:
                lstm_pred = self.lstm.predict_next_days(stock_data, n_days=days_ahead)
                lstm_conf = self.lstm.calculate_confidence(stock_data)

                results['lstm_predictions'] = lstm_pred
                predictions_list.append(lstm_pred)
                confidences.append(lstm_conf)

                print(f"✅ LSTM: {lstm_pred[-1]:.2f} (confidence: {lstm_conf:.2f})")
            except Exception as e:
                print(f"⚠️ LSTM prediction failed: {e}")

        # 2. Ensemble Prediction
        if self.ensemble and self.ensemble.is_trained:
            try:
                ens_pred, ens_conf = self.ensemble.predict(stock_data, days_ahead=days_ahead)

                results['ensemble_predictions'] = ens_pred
                predictions_list.append(ens_pred)
                confidences.append(ens_conf)

                print(f"✅ Ensemble: {ens_pred[-1]:.2f} (confidence: {ens_conf:.2f})")
            except Exception as e:
                print(f"⚠️ Ensemble prediction failed: {e}")

        # 3. RL Recommendation
        if self.rl_agent and self.rl_agent.is_trained:
            try:
                # RL gives action recommendations, not price predictions
                results['rl_recommendation'] = "Portfolio optimization available"
                print(f"✅ RL: Agent ready for portfolio optimization")
            except Exception as e:
                print(f"⚠️ RL recommendation failed: {e}")

        # Consensus Prediction (weighted average)
        if predictions_list:
            # Weight by confidence
            if confidences:
                weights = np.array(confidences) / sum(confidences)
                consensus = np.average(predictions_list, axis=0, weights=weights)
            else:
                consensus = np.mean(predictions_list, axis=0)

            results['consensus_prediction'] = consensus
            results['confidence'] = np.mean(confidences) if confidences else 0.5

            print(f"\n🎯 Consensus Prediction: {consensus[-1]:.2f}")
            print(f"   Overall Confidence: {results['confidence'] * 100:.1f}%")

        return results

    def optimize_portfolio_with_rl(self, stock_data, initial_balance=10000):
        """
        Use RL to optimize portfolio

        Returns:
            optimization_results: Trading strategy and expected returns
        """
        if not self.rl_agent or not self.rl_agent.is_trained:
            return None

        try:
            results = self.rl_agent.optimize_portfolio(stock_data, initial_balance)
            return results
        except Exception as e:
            print(f"❌ Portfolio optimization failed: {e}")
            return None

    def get_complete_analysis(self, stock_data, stock_symbol="UNKNOWN"):
        """
        Complete AI analysis combining all models

        Returns:
            complete_analysis: Dict with all insights
        """
        print("\n" + "=" * 70)
        print(f"📊 COMPLETE AI ANALYSIS FOR {stock_symbol}")
        print("=" * 70)

        analysis = {
            'symbol': stock_symbol,
            'timestamp': datetime.now(),
            'predictions': None,
            'portfolio_optimization': None,
            'recommendation': 'HOLD',
            'confidence': 0.0
        }

        # Get predictions
        predictions = self.get_comprehensive_prediction(stock_data, days_ahead=7)
        analysis['predictions'] = predictions

        # Get RL portfolio optimization
        if self.rl_agent and self.rl_agent.is_trained:
            portfolio_opt = self.optimize_portfolio_with_rl(stock_data)
            analysis['portfolio_optimization'] = portfolio_opt

        # Generate recommendation
        if predictions['consensus_prediction'] is not None:
            current_price = stock_data['Close'].iloc[-1]
            predicted_price = predictions['consensus_prediction'][-1]

            change_pct = ((predicted_price - current_price) / current_price) * 100

            if change_pct > 5:
                analysis['recommendation'] = 'STRONG BUY'
            elif change_pct > 2:
                analysis['recommendation'] = 'BUY'
            elif change_pct < -5:
                analysis['recommendation'] = 'STRONG SELL'
            elif change_pct < -2:
                analysis['recommendation'] = 'SELL'
            else:
                analysis['recommendation'] = 'HOLD'

            analysis['confidence'] = predictions['confidence']

        print(f"\n🎯 Final Recommendation: {analysis['recommendation']}")
        print(f"   Confidence: {analysis['confidence'] * 100:.1f}%")
        print("=" * 70)

        return analysis


def demo_complete_system():
    """
    Demo of complete AI system
    """
    import yfinance as yf

    print("\n" + "=" * 70)
    print("🎬 COMPLETE AI SYSTEM DEMO")
    print("=" * 70)

    # Fetch data
    print("\n📡 Fetching AAPL stock data...")
    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="2y")

    if data.empty:
        print("❌ Could not fetch data")
        return

    print(f"✅ Loaded {len(data)} days of data")

    # Initialize AI system
    ai_system = MasterAISystem()
    ai_system.initialize_all()

    # Train all models (quick training for demo)
    print("\n⏳ Training all AI models (this may take 5-10 minutes)...")
    training_results = ai_system.train_all_models(
        data,
        epochs_lstm=10,  # Reduced for demo
        timesteps_rl=5000  # Reduced for demo
    )

    # Get complete analysis
    analysis = ai_system.get_complete_analysis(data, stock_symbol="AAPL")

    print("\n✅ Complete AI System Demo Finished!")
    print(f"   Components trained: {sum(1 for r in training_results.values() if r.get('status') == 'success')}")


if __name__ == "__main__":
    demo_complete_system()