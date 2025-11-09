"""
Final AI Recommendation System
- Uses backtesting to prove accuracy
- Realistic predictions
- BUY recommendations only
FIXED: Added run_backtests() method
"""

import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf

from .improved_lstm import ImprovedLSTM
from .ensemble_predictor import EnsembleStockPredictor
from .backtesting_engine import BacktestingEngine


class FinalRecommendationSystem:
    """
    Production-grade recommendation system

    Features:
    - Backtested accuracy
    - Realistic predictions
    - BUY-only recommendations
    - Confidence scores based on actual performance
    """

    def __init__(self):
        self.trained_models = {}
        self.backtest_results = {}
        self.is_backtested = False

    def run_backtests(self, symbols, end_date=None):
        """
        Run backtest on multiple stocks
        Alias for run_complete_backtest for dashboard compatibility
        """
        print("\n🧪 Running Backtests...")

        engine = BacktestingEngine()

        # Run backtest
        backtest_results = engine.run_multiple_stocks_backtest(
            ImprovedLSTM,
            symbols,
            end_date=end_date
        )

        self.backtest_results = backtest_results
        self.is_backtested = True

        return backtest_results

    def run_complete_backtest(self, symbols, end_date=None):
        """
        Run backtest on multiple stocks to prove accuracy
        """
        print("\n" + "=" * 70)
        print("🧪 RUNNING COMPLETE BACKTEST (Proof of Accuracy)")
        print("=" * 70)

        engine = BacktestingEngine()

        # Run backtest
        backtest_results = engine.run_multiple_stocks_backtest(
            ImprovedLSTM,
            symbols,
            end_date=end_date
        )

        # Calculate portfolio performance
        portfolio_perf = engine.calculate_portfolio_performance(backtest_results)

        self.backtest_results = backtest_results
        self.is_backtested = True

        # Create report
        report = {
            'backtest_results': backtest_results,
            'portfolio_performance': portfolio_perf,
            'summary': {
                'stocks_tested': len([r for r in backtest_results.values() if 'metrics' in r]),
                'avg_mape': np.mean([r['metrics']['MAPE'] for r in backtest_results.values() if 'metrics' in r]),
                'avg_direction_accuracy': np.mean([r['metrics']['Direction_Accuracy'] for r in backtest_results.values() if 'metrics' in r]),
                'portfolio_return': portfolio_perf['total_return'],
                'win_rate': (portfolio_perf['winning_trades'] /
                           (portfolio_perf['winning_trades'] + portfolio_perf['losing_trades']) * 100)
                           if (portfolio_perf['winning_trades'] + portfolio_perf['losing_trades']) > 0 else 0
            }
        }

        return report

    def train_models(self, symbols, stock_data=None):
        """
        Train models on full dataset
        Returns training results dict
        """
        print("\n📚 Training models on complete dataset...")

        training_results = {}

        for symbol in symbols:
            try:
                # Fetch data if not provided
                if stock_data is None:
                    ticker = yf.Ticker(symbol)
                    df = ticker.history(period='1y')
                    df = df.reset_index()
                    df['Symbol'] = symbol
                    df['Date'] = pd.to_datetime(df['Date'])
                else:
                    df = stock_data[stock_data['Symbol'] == symbol].copy()

                if len(df) < 100:
                    training_results[symbol] = {'status': 'failed', 'error': 'Insufficient data'}
                    continue

                # Train LSTM
                lstm = ImprovedLSTM(sequence_length=60)
                lstm.build_model()
                lstm.train(df.sort_values('Date'), epochs=20, batch_size=32, verbose=0)

                # Train Ensemble
                ensemble = EnsembleStockPredictor()
                ensemble.train(df.sort_values('Date'), target_days=1)

                self.trained_models[symbol] = {
                    'lstm': lstm,
                    'ensemble': ensemble,
                    'last_price': df['Close'].iloc[-1]
                }

                training_results[symbol] = {'status': 'success'}
                print(f"   ✅ {symbol} trained")

            except Exception as e:
                print(f"   ❌ {symbol} failed: {e}")
                training_results[symbol] = {'status': 'failed', 'error': str(e)}

        return training_results

    def train_models_on_full_data(self, stock_data, symbols):
        """
        Legacy method name - calls train_models
        """
        return self.train_models(symbols, stock_data)

    def generate_recommendations(self, user_profile, top_n=10, stock_data=None):
        """
        Generate BUY recommendations
        Returns DataFrame with recommendations
        """
        if not self.trained_models:
            raise ValueError("Train models first!")

        print("\n💎 Generating BUY Recommendations...")

        recommendations = []

        for symbol, models in self.trained_models.items():
            try:
                # Fetch data if not provided
                if stock_data is None:
                    ticker = yf.Ticker(symbol)
                    df = ticker.history(period='6mo')
                    df = df.reset_index()
                    df['Symbol'] = symbol
                    df['Date'] = pd.to_datetime(df['Date'])
                else:
                    df = stock_data[stock_data['Symbol'] == symbol].copy()

                df = df.sort_values('Date')
                current_price = df['Close'].iloc[-1]

                # Get predictions from both models
                lstm_pred = models['lstm'].predict_next_days(df, n_days=7)
                ensemble_pred, ensemble_conf = models['ensemble'].predict(df, days_ahead=7)

                # Consensus prediction
                consensus_pred = (lstm_pred[-1] + ensemble_pred[-1]) / 2

                # Expected return
                expected_return = ((consensus_pred - current_price) / current_price) * 100

                # Get backtest accuracy if available
                backtest_conf = 0.7
                if symbol in self.backtest_results and 'metrics' in self.backtest_results[symbol]:
                    backtest_mape = self.backtest_results[symbol]['metrics']['MAPE']
                    backtest_conf = max(0.5, min(0.9, 1 - (backtest_mape / 50)))

                # Combined confidence
                ai_confidence = (backtest_conf + models['lstm'].calculate_confidence(df)) / 2

                # Only recommend BUY if positive expected return
                if expected_return > 1:  # At least 1% growth
                    recommendations.append({
                        'Symbol': symbol,
                        'Current Price': current_price,
                        'Predicted Price (7d)': consensus_pred,
                        'Expected Return (%)': expected_return,
                        'AI Confidence': ai_confidence,
                        'Backtest MAPE': self.backtest_results[symbol]['metrics']['MAPE']
                                        if symbol in self.backtest_results and 'metrics' in self.backtest_results[symbol]
                                        else None,
                        'Recommendation': 'BUY',
                        'LSTM Prediction': lstm_pred[-1],
                        'Ensemble Prediction': ensemble_pred[-1],
                        'Score': expected_return * ai_confidence
                    })

            except Exception as e:
                print(f"   ⚠️ {symbol}: {e}")

        if not recommendations:
            print("   ⚠️ No BUY recommendations generated")
            return pd.DataFrame()

        # Sort by score
        recommendations_df = pd.DataFrame(recommendations)
        recommendations_df = recommendations_df.sort_values('Score', ascending=False).head(top_n)

        print(f"✅ Generated {len(recommendations_df)} BUY recommendations")

        return recommendations_df

    def get_buy_recommendations(self, stock_data, user_profile, top_n=10):
        """
        Legacy method name - calls generate_recommendations
        """
        return self.generate_recommendations(user_profile, top_n, stock_data)

    def project_portfolio(self, recommendations, initial_balance=50000):
        """
        Project portfolio allocation based on recommendations
        """
        if recommendations.empty:
            return {
                'allocation': {},
                'total_invested': 0,
                'cash_remaining': initial_balance,
                'expected_portfolio_value': initial_balance,
                'expected_return_pct': 0
            }

        # Allocate equally among top picks (max 10% per stock)
        num_stocks = min(len(recommendations), 10)
        allocation_per_stock = initial_balance * 0.1

        allocation = {}
        total_invested = 0
        expected_value = 0

        for idx, row in recommendations.head(num_stocks).iterrows():
            symbol = row['Symbol']
            current_price = row['Current Price']
            predicted_price = row['Predicted Price (7d)']

            shares = int(allocation_per_stock / current_price)
            cost = shares * current_price
            expected_val = shares * predicted_price

            allocation[symbol] = {
                'shares': shares,
                'cost': cost,
                'expected_value': expected_val,
                'expected_return': ((expected_val - cost) / cost) * 100
            }

            total_invested += cost
            expected_value += expected_val

        cash_remaining = initial_balance - total_invested
        expected_portfolio_value = expected_value + cash_remaining
        expected_return_pct = ((expected_portfolio_value - initial_balance) / initial_balance) * 100

        return {
            'allocation': allocation,
            'total_invested': total_invested,
            'cash_remaining': cash_remaining,
            'expected_portfolio_value': expected_portfolio_value,
            'expected_return_pct': expected_return_pct
        }

    def run_final_simulation(self, stock_data, user_profile, initial_balance=50000):
        """
        Complete simulation with backtesting
        """
        print("\n" + "=" * 70)
        print("🎬 FINAL AI SIMULATION WITH BACKTESTING")
        print("=" * 70)

        results = {
            'start_time': datetime.now(),
            'backtest_report': None,
            'recommendations': None,
            'summary': {}
        }

        # Get symbols
        symbols = stock_data['Symbol'].unique()[:10]  # Top 10

        # Step 1: Backtest
        print("\n📊 Step 1: Running Backtest (Proves Accuracy)...")
        backtest_report = self.run_complete_backtest(symbols)
        results['backtest_report'] = backtest_report

        # Step 2: Train on full data
        print("\n🎓 Step 2: Training on Full Data...")
        self.train_models_on_full_data(stock_data, symbols)

        # Step 3: Generate recommendations
        print("\n💎 Step 3: Generating BUY Recommendations...")
        recommendations = self.get_buy_recommendations(stock_data, user_profile)
        results['recommendations'] = recommendations

        # Summary
        results['summary'] = {
            'backtest_accuracy': backtest_report['summary']['avg_mape'],
            'backtest_return': backtest_report['summary']['portfolio_return'],
            'num_recommendations': len(recommendations),
            'avg_confidence': recommendations['AI Confidence'].mean() if len(recommendations) > 0 else 0,
            'top_pick': recommendations.iloc[0]['Symbol'] if len(recommendations) > 0 else None
        }

        results['end_time'] = datetime.now()
        results['duration'] = (results['end_time'] - results['start_time']).total_seconds()

        print("\n" + "=" * 70)
        print("✅ SIMULATION COMPLETE!")
        print(f"   Duration: {results['duration']:.1f}s")
        print(f"   Backtest Accuracy: {results['summary']['backtest_accuracy']:.2f}% MAPE")
        print(f"   Backtest Return: {results['summary']['backtest_return']:+.2f}%")
        print("=" * 70)

        return results