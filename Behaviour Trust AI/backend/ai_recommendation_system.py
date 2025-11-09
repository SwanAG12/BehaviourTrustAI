"""
AI-Powered Recommendation System
Uses LSTM + Ensemble to generate recommendations (not just cosine similarity)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

try:
    from .lstm_predictor import StockPriceLSTM
    from .ensemble_predictor import EnsembleStockPredictor
    MODELS_AVAILABLE = True
except:
    MODELS_AVAILABLE = False


class AIRecommendationSystem:
    """
    Complete AI recommendation system that:
    1. Trains LSTM + Ensemble on multiple stocks
    2. Predicts future prices using AI
    3. Ranks stocks based on AI predictions (not just similarity)
    4. Generates confidence scores
    """

    def __init__(self):
        self.trained_models = {}  # {symbol: {'lstm': model, 'ensemble': model}}
        self.predictions = {}     # {symbol: {'lstm': array, 'ensemble': array}}
        self.is_trained = False
        self.loaded_from_disk = False

    def load_pretrained_models(self, models_dir='trained_models'):
        """
        Load pre-trained models from disk (FAST!)

        Returns:
            bool: True if models loaded successfully
        """
        print("\n🔄 Loading pre-trained AI models from disk...")

        try:
            from train_and_save_models import ModelManager

            manager = ModelManager(models_dir=models_dir)
            loaded_models, metadata = manager.load_all_models()

            if loaded_models is None:
                return False

            # Store loaded models
            self.trained_models = loaded_models
            self.is_trained = True
            self.loaded_from_disk = True

            print(f"✅ Loaded {len(loaded_models)} pre-trained models")
            print("   No training needed - ready for instant predictions!")

            return True

        except Exception as e:
            print(f"⚠️ Could not load pre-trained models: {e}")
            return False

    def train_on_multiple_stocks(self, stock_data, symbols=None, epochs_lstm=15, quick_mode=False):
        """
        Train AI models on multiple stocks simultaneously

        Args:
            stock_data: DataFrame with all stocks
            symbols: List of symbols to train (if None, uses top stocks)
            epochs_lstm: LSTM training epochs
            quick_mode: If True, trains faster with fewer epochs

        Returns:
            training_results: Dict with status for each stock
        """
        print("\n" + "="*70)
        print("🤖 TRAINING AI MODELS ON MULTIPLE STOCKS")
        print("="*70)

        if symbols is None:
            # Get stocks with most data
            symbol_counts = stock_data['Symbol'].value_counts()
            symbols = symbol_counts[symbol_counts > 100].index[:10].tolist()

        print(f"\n📊 Training on {len(symbols)} stocks: {', '.join(symbols)}")

        if quick_mode:
            epochs_lstm = 10
            print("⚡ Quick mode: Using fewer epochs for faster training")

        training_results = {}

        for i, symbol in enumerate(symbols, 1):
            print(f"\n[{i}/{len(symbols)}] Training models for {symbol}...")

            # Get stock data
            symbol_data = stock_data[stock_data['Symbol'] == symbol].sort_values('Date')

            if len(symbol_data) < 100:
                print(f"⚠️ Skipping {symbol} - insufficient data ({len(symbol_data)} days)")
                training_results[symbol] = {'status': 'skipped', 'reason': 'insufficient_data'}
                continue

            try:
                # Train LSTM
                print(f"   🧠 Training LSTM neural network...")
                lstm_model = StockPriceLSTM(sequence_length=60)
                lstm_model.train(symbol_data, epochs=epochs_lstm, batch_size=32)

                # Get LSTM predictions
                lstm_predictions = lstm_model.predict_next_days(symbol_data, n_days=7)
                lstm_confidence = lstm_model.calculate_confidence(symbol_data)

                # Train Ensemble
                print(f"   🎯 Training Ensemble ML models...")
                ensemble_model = EnsembleStockPredictor()
                ensemble_model.train(symbol_data, target_days=1)

                # Get Ensemble predictions
                ensemble_predictions, ensemble_confidence = ensemble_model.predict(symbol_data, days_ahead=7)

                # Store models and predictions
                self.trained_models[symbol] = {
                    'lstm': lstm_model,
                    'ensemble': ensemble_model,
                    'data': symbol_data
                }

                self.predictions[symbol] = {
                    'lstm': lstm_predictions,
                    'ensemble': ensemble_predictions,
                    'lstm_confidence': lstm_confidence,
                    'ensemble_confidence': ensemble_confidence,
                    'current_price': symbol_data['Close'].iloc[-1]
                }

                training_results[symbol] = {
                    'status': 'success',
                    'lstm_confidence': lstm_confidence,
                    'ensemble_confidence': ensemble_confidence
                }

                print(f"   ✅ {symbol} trained successfully!")
                print(f"      LSTM confidence: {lstm_confidence*100:.1f}%")
                print(f"      Ensemble confidence: {ensemble_confidence*100:.1f}%")

            except Exception as e:
                print(f"   ❌ {symbol} failed: {str(e)}")
                training_results[symbol] = {'status': 'failed', 'error': str(e)}

        self.is_trained = True

        successful = sum(1 for r in training_results.values() if r.get('status') == 'success')

        print("\n" + "="*70)
        print(f"🎉 AI TRAINING COMPLETE!")
        print(f"   Successfully trained: {successful}/{len(symbols)} stocks")
        print("="*70)

        return training_results

    def get_ai_recommendations(self, user_profile, top_n=5):
        """
        Get recommendations based on AI predictions (not similarity)

        Args:
            user_profile: User risk profile
            top_n: Number of recommendations

        Returns:
            DataFrame with AI-ranked recommendations
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first! Call train_on_multiple_stocks()")

        print("\n🤖 Generating AI-powered recommendations...")

        recommendations = []

        for symbol, preds in self.predictions.items():
            current_price = preds['current_price']

            # Get consensus prediction (average of LSTM and Ensemble)
            lstm_pred = preds['lstm'][-1]  # 7-day prediction
            ensemble_pred = preds['ensemble'][-1]

            # Weighted average based on confidence
            lstm_conf = preds['lstm_confidence']
            ensemble_conf = preds['ensemble_confidence']

            total_conf = lstm_conf + ensemble_conf
            if total_conf > 0:
                consensus_pred = (lstm_pred * lstm_conf + ensemble_pred * ensemble_conf) / total_conf
            else:
                consensus_pred = (lstm_pred + ensemble_pred) / 2

            # Calculate expected return
            expected_return = (consensus_pred - current_price) / current_price

            # Calculate AI confidence (average of both models)
            ai_confidence = (lstm_conf + ensemble_conf) / 2

            # Calculate volatility (from predictions variance)
            pred_volatility = np.std([lstm_pred, ensemble_pred]) / current_price

            # Calculate AI score based on user profile
            # This is where user preferences come in
            risk_adjusted_score = self._calculate_risk_adjusted_score(
                expected_return,
                pred_volatility,
                ai_confidence,
                user_profile
            )

            recommendations.append({
                'Symbol': symbol,
                'Current Price': current_price,
                'AI Predicted Price (7d)': consensus_pred,
                'Expected Return (%)': expected_return * 100,
                'AI Confidence': ai_confidence,
                'Volatility': pred_volatility,
                'AI Score': risk_adjusted_score,
                'LSTM Prediction': lstm_pred,
                'Ensemble Prediction': ensemble_pred,
                'Recommendation': 'BUY' if expected_return > 0.02 else 'HOLD' if expected_return > -0.02 else 'SELL'
            })

        # Convert to DataFrame and sort by AI score
        recs_df = pd.DataFrame(recommendations)
        recs_df = recs_df.sort_values('AI Score', ascending=False).head(top_n)

        print(f"✅ Generated {len(recs_df)} AI-powered recommendations")

        return recs_df

    def _calculate_risk_adjusted_score(self, expected_return, volatility, confidence, user_profile):
        """
        Calculate risk-adjusted score based on user profile

        Higher score = better match for user's risk profile
        """
        risk_pref = user_profile['risk_preference']
        vol_tolerance = user_profile['volatility_tolerance']

        # Base score: expected return weighted by confidence
        base_score = expected_return * confidence

        # Adjust for volatility based on user tolerance
        if volatility > vol_tolerance:
            # Penalize high volatility if user has low tolerance
            vol_penalty = (volatility - vol_tolerance) * (1 - risk_pref)
            base_score -= vol_penalty

        # Boost for risk-seeking users if high return potential
        if risk_pref > 0.7 and expected_return > 0.05:
            base_score *= 1.2

        # Boost for conservative users if stable prediction
        if risk_pref < 0.3 and volatility < 0.05:
            base_score *= 1.2

        return base_score

    def get_detailed_analysis(self, symbol):
        """
        Get detailed AI analysis for a specific stock

        Returns:
            Dict with comprehensive analysis
        """
        if symbol not in self.predictions:
            return None

        preds = self.predictions[symbol]

        analysis = {
            'symbol': symbol,
            'current_price': preds['current_price'],
            'lstm_7d_prediction': preds['lstm'][-1],
            'ensemble_7d_prediction': preds['ensemble'][-1],
            'lstm_confidence': preds['lstm_confidence'],
            'ensemble_confidence': preds['ensemble_confidence'],
            'lstm_all_predictions': preds['lstm'],
            'ensemble_all_predictions': preds['ensemble'],
            'consensus_prediction': (preds['lstm'][-1] + preds['ensemble'][-1]) / 2,
            'expected_change_pct': ((preds['lstm'][-1] + preds['ensemble'][-1]) / 2 - preds['current_price']) / preds['current_price'] * 100
        }

        return analysis

    def run_final_simulation(self, user_profile, stock_data, initial_balance=50000):
        """
        Run complete simulation for final presentation

        This is what you show to the teacher!

        Returns:
            Complete simulation results
        """
        print("\n" + "="*70)
        print("🎬 RUNNING FINAL AI SIMULATION")
        print("="*70)

        simulation_results = {
            'start_time': datetime.now(),
            'user_profile': user_profile,
            'initial_balance': initial_balance,
            'training_results': None,
            'recommendations': None,
            'detailed_analyses': {},
            'portfolio_projection': None
        }

        # Step 1: Train AI models
        print("\n📚 Step 1: Training AI models on multiple stocks...")
        training_results = self.train_on_multiple_stocks(
            stock_data,
            symbols=None,  # Auto-select top stocks
            quick_mode=False  # Full training for presentation
        )
        simulation_results['training_results'] = training_results

        # Step 2: Generate AI recommendations
        print("\n💎 Step 2: Generating AI-powered recommendations...")
        recommendations = self.get_ai_recommendations(user_profile, top_n=10)
        simulation_results['recommendations'] = recommendations

        print("\n📊 Top AI Recommendations:")
        for idx, row in recommendations.head(5).iterrows():
            print(f"   {row['Symbol']}: {row['Recommendation']} - Expected Return: {row['Expected Return (%)']:+.2f}% (Confidence: {row['AI Confidence']*100:.1f}%)")

        # Step 3: Detailed analysis for top picks
        print("\n🔍 Step 3: Detailed analysis of top picks...")
        for symbol in recommendations['Symbol'].head(5):
            analysis = self.get_detailed_analysis(symbol)
            simulation_results['detailed_analyses'][symbol] = analysis

            print(f"\n   {symbol}:")
            print(f"      Current: ${analysis['current_price']:.2f}")
            print(f"      LSTM predicts: ${analysis['lstm_7d_prediction']:.2f} (confidence: {analysis['lstm_confidence']*100:.1f}%)")
            print(f"      Ensemble predicts: ${analysis['ensemble_7d_prediction']:.2f} (confidence: {analysis['ensemble_confidence']*100:.1f}%)")
            print(f"      Expected change: {analysis['expected_change_pct']:+.2f}%")

        # Step 4: Portfolio projection
        print("\n💰 Step 4: Portfolio projection...")
        top_picks = recommendations.head(5)
        portfolio_value = initial_balance

        allocation = {}
        for idx, row in top_picks.iterrows():
            # Allocate based on AI score
            allocation_pct = row['AI Score'] / top_picks['AI Score'].sum()
            allocated_amount = portfolio_value * allocation_pct * 0.8  # Invest 80%
            shares = int(allocated_amount / row['Current Price'])
            allocation[row['Symbol']] = {
                'shares': shares,
                'cost': shares * row['Current Price'],
                'expected_value': shares * row['AI Predicted Price (7d)'],
                'expected_return': row['Expected Return (%)']
            }

        total_invested = sum(a['cost'] for a in allocation.values())
        total_expected = sum(a['expected_value'] for a in allocation.values())
        cash_remaining = portfolio_value - total_invested

        simulation_results['portfolio_projection'] = {
            'allocation': allocation,
            'total_invested': total_invested,
            'cash_remaining': cash_remaining,
            'expected_portfolio_value': total_expected + cash_remaining,
            'expected_return_pct': ((total_expected + cash_remaining - portfolio_value) / portfolio_value) * 100
        }

        print(f"\n   Total invested: ${total_invested:,.2f}")
        print(f"   Cash remaining: ${cash_remaining:,.2f}")
        print(f"   Expected 7-day value: ${total_expected + cash_remaining:,.2f}")
        print(f"   Expected return: {simulation_results['portfolio_projection']['expected_return_pct']:+.2f}%")

        simulation_results['end_time'] = datetime.now()
        simulation_results['duration'] = (simulation_results['end_time'] - simulation_results['start_time']).total_seconds()

        print("\n" + "="*70)
        print(f"✅ SIMULATION COMPLETE! (Duration: {simulation_results['duration']:.1f}s)")
        print("="*70)

        return simulation_results


def quick_demo():
    """Quick demo of AI recommendation system"""
    import yfinance as yf

    print("🎬 AI Recommendation System Demo")

    # Fetch multiple stocks
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    all_data = []

    for symbol in symbols:
        data = yf.Ticker(symbol).history(period="1y")
        data['Symbol'] = symbol
        all_data.append(data.reset_index())

    stock_data = pd.concat(all_data)

    # Create system
    ai_system = AIRecommendationSystem()

    # Run simulation
    user_profile = {
        'risk_preference': 0.6,
        'volatility_tolerance': 0.5,
        'investment_frequency': 0.4
    }

    results = ai_system.run_final_simulation(user_profile, stock_data)

    print("\n✅ Demo complete!")


if __name__ == "__main__":
    quick_demo()