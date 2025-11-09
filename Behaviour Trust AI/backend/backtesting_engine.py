"""
Backtesting Engine - FIXED TIMEZONE ISSUE
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')


class BacktestingEngine:
    """
    Professional backtesting framework
    FIXED: Handles timezone-aware dates from yfinance
    """

    def __init__(self):
        self.train_data = {}
        self.test_data = {}
        self.predictions = {}
        self.actual_values = {}
        self.metrics = {}

    def prepare_backtest_data(self, symbol, end_date=None, train_days=110, test_days=10):
        """
        Prepare data for backtesting
        FIXED: Properly handles timezone-aware dates
        """
        if end_date is None:
            end_date = datetime.now()
        elif isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)

        # Calculate dates
        test_start = end_date - timedelta(days=test_days)
        train_start = test_start - timedelta(days=train_days + 30)

        print(f"\n📅 Backtest Period for {symbol}:")
        print(f"   Training: {train_start.date()} to {test_start.date()}")
        print(f"   Testing:  {test_start.date()} to {end_date.date()}")

        # Fetch data
        try:
            ticker = yf.Ticker(symbol)
            fetch_start = train_start - timedelta(days=60)
            data = ticker.history(start=fetch_start, end=end_date + timedelta(days=1))

            if data.empty:
                raise ValueError(f"No data available for {symbol}")

            # Convert to DataFrame format - HANDLE TIMEZONE
            data = data.reset_index()
            data['Symbol'] = symbol

            # CRITICAL FIX: Remove timezone info to make comparison work
            if hasattr(data['Date'].dtype, 'tz') and data['Date'].dtype.tz is not None:
                data['Date'] = data['Date'].dt.tz_localize(None)

            data['Date'] = pd.to_datetime(data['Date'])

            # Now comparison will work!
            train_data = data[data['Date'] < test_start].copy()
            test_data = data[data['Date'] >= test_start].copy()

            actual_test_days = len(test_data)

            print(f"   ✅ Fetched {len(train_data)} training days, {actual_test_days} test days")

            if len(train_data) < 60:
                raise ValueError(f"Insufficient training data: {len(train_data)} days")

            return train_data, test_data

        except Exception as e:
            print(f"   ❌ Failed to fetch data: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def run_backtest(self, model_class, symbol, train_data, test_data):
        """Run backtest: Train model, predict, compare to actual"""
        print(f"\n🎯 Running Backtest for {symbol}...")

        try:
            # Create model instance
            print("   📚 Initializing model...")
            model = model_class()

            # Build model (for LSTM)
            if hasattr(model, 'build_model'):
                model.build_model(input_shape=(60, 1))

            # Train model on training data
            print("   🧠 Training model on historical data...")
            if hasattr(model, 'train'):
                model.train(train_data, epochs=20, batch_size=32, verbose=0)
            else:
                raise ValueError("Model must have 'train' method")

            # Predict test period
            print("   🔮 Generating predictions...")
            n_days = len(test_data)

            if hasattr(model, 'predict_next_days'):
                predictions = model.predict_next_days(train_data, n_days=n_days)
            else:
                raise ValueError("Model must have 'predict_next_days' method")

            # Get actual values
            actual = test_data['Close'].values

            # Ensure same length
            min_len = min(len(predictions), len(actual))
            predictions = np.array(predictions[:min_len])
            actual = np.array(actual[:min_len])

            # Remove any NaN or inf values
            valid_mask = ~(np.isnan(predictions) | np.isnan(actual) |
                          np.isinf(predictions) | np.isinf(actual))
            predictions = predictions[valid_mask]
            actual = actual[valid_mask]

            if len(predictions) == 0:
                raise ValueError("No valid predictions generated")

            # Calculate metrics
            mae = mean_absolute_error(actual, predictions)
            rmse = np.sqrt(mean_squared_error(actual, predictions))

            # MAPE calculation with protection
            mape_values = np.abs((actual - predictions) / actual)
            mape_values = mape_values[~np.isinf(mape_values)]
            mape = np.mean(mape_values) * 100 if len(mape_values) > 0 else 0

            # Direction accuracy
            if len(actual) > 1:
                actual_direction = np.diff(actual) > 0
                pred_direction = np.diff(predictions) > 0
                direction_accuracy = np.mean(actual_direction == pred_direction) * 100
            else:
                direction_accuracy = 0

            # R² score
            try:
                r2 = r2_score(actual, predictions)
            except:
                r2 = 0

            results = {
                'symbol': symbol,
                'predictions': predictions.tolist(),
                'actual': actual.tolist(),
                'dates': test_data['Date'].iloc[:min_len].dt.strftime('%Y-%m-%d').tolist(),
                'metrics': {
                    'MAE': float(mae),
                    'RMSE': float(rmse),
                    'MAPE': float(mape),
                    'Direction_Accuracy': float(direction_accuracy),
                    'R2': float(r2)
                },
                'train_days': len(train_data),
                'test_days': min_len
            }

            print(f"\n   📊 Backtest Results:")
            print(f"      MAE: ${mae:.2f}")
            print(f"      RMSE: ${rmse:.2f}")
            print(f"      MAPE: {mape:.2f}%")
            print(f"      Direction Accuracy: {direction_accuracy:.1f}%")
            print(f"      R²: {r2:.3f}")

            return results

        except Exception as e:
            print(f"   ❌ Backtest failed: {e}")
            import traceback
            traceback.print_exc()
            return {'symbol': symbol, 'error': str(e)}

    def run_multiple_stocks_backtest(self, model_class, symbols, end_date=None):
        """Run backtest on multiple stocks"""
        print("\n" + "=" * 70)
        print("🧪 RUNNING MULTI-STOCK BACKTEST")
        print("=" * 70)

        all_results = {}

        for i, symbol in enumerate(symbols, 1):
            print(f"\n[{i}/{len(symbols)}] Backtesting {symbol}...")

            try:
                # Prepare data
                train_data, test_data = self.prepare_backtest_data(
                    symbol, end_date=end_date
                )

                if train_data is None or len(train_data) < 60:
                    print(f"   ⚠️ Skipping {symbol} - insufficient data")
                    all_results[symbol] = {'symbol': symbol, 'error': 'Insufficient data'}
                    continue

                # Run backtest
                results = self.run_backtest(model_class, symbol, train_data, test_data)
                all_results[symbol] = results

            except Exception as e:
                print(f"   ❌ Error processing {symbol}: {e}")
                all_results[symbol] = {'symbol': symbol, 'error': str(e)}

        # Summary
        print("\n" + "=" * 70)
        print("📊 BACKTEST SUMMARY")
        print("=" * 70)

        valid_results = {k: v for k, v in all_results.items() if 'metrics' in v}

        if valid_results:
            avg_mape = np.mean([r['metrics']['MAPE'] for r in valid_results.values()])
            avg_direction = np.mean([r['metrics']['Direction_Accuracy'] for r in valid_results.values()])
            avg_r2 = np.mean([r['metrics']['R2'] for r in valid_results.values()])

            print(f"\n   ✅ Successfully tested: {len(valid_results)}/{len(symbols)} stocks")
            print(f"   📊 Average MAPE: {avg_mape:.2f}%")
            print(f"   🎯 Average Direction Accuracy: {avg_direction:.1f}%")
            print(f"   📈 Average R²: {avg_r2:.3f}")

            # Best and worst
            if len(valid_results) > 1:
                best = min(valid_results.items(), key=lambda x: x[1]['metrics']['MAPE'])
                worst = max(valid_results.items(), key=lambda x: x[1]['metrics']['MAPE'])

                print(f"\n   🏆 Best: {best[0]} (MAPE: {best[1]['metrics']['MAPE']:.2f}%)")
                print(f"   📉 Needs Improvement: {worst[0]} (MAPE: {worst[1]['metrics']['MAPE']:.2f}%)")

            # Accuracy rating
            if avg_mape < 5:
                print(f"\n   🎉 EXCELLENT accuracy! (MAPE < 5%)")
            elif avg_mape < 10:
                print(f"\n   ✅ GOOD accuracy! (MAPE < 10%)")
            else:
                print(f"\n   ⚠️  Moderate accuracy. Consider more training data.")

        else:
            print("\n   ❌ No successful backtests. Check errors above.")

        return all_results

    def calculate_portfolio_performance(self, backtest_results, initial_balance=50000):
        """Simulate portfolio performance based on backtest predictions"""
        print("\n💰 Calculating Portfolio Performance Based on Backtest...")

        valid_results = {k: v for k, v in backtest_results.items() if 'metrics' in v}

        if not valid_results:
            return {
                'initial_balance': initial_balance,
                'final_balance': initial_balance,
                'total_return': 0,
                'trades': [],
                'winning_trades': 0,
                'losing_trades': 0
            }

        portfolio_performance = {
            'initial_balance': initial_balance,
            'trades': [],
            'final_balance': initial_balance,
            'total_return': 0,
            'winning_trades': 0,
            'losing_trades': 0
        }

        balance = initial_balance
        allocation_per_stock = initial_balance * 0.1

        for symbol, results in valid_results.items():
            predictions = np.array(results['predictions'])
            actual = np.array(results['actual'])

            if len(predictions) < 2 or len(actual) < 2:
                continue

            predicted_return = (predictions[-1] - actual[0]) / actual[0]
            actual_return = (actual[-1] - actual[0]) / actual[0]

            if predicted_return > 0.02:
                shares = allocation_per_stock / actual[0]
                profit = shares * (actual[-1] - actual[0])

                trade = {
                    'symbol': symbol,
                    'action': 'BUY',
                    'predicted_return': predicted_return * 100,
                    'actual_return': actual_return * 100,
                    'profit': profit,
                    'invested': allocation_per_stock
                }

                portfolio_performance['trades'].append(trade)
                balance += profit

                if profit > 0:
                    portfolio_performance['winning_trades'] += 1
                else:
                    portfolio_performance['losing_trades'] += 1

        portfolio_performance['final_balance'] = balance
        portfolio_performance['total_return'] = ((balance - initial_balance) / initial_balance) * 100

        print(f"\n   💵 Initial Balance: ${initial_balance:,.2f}")
        print(f"   💰 Final Balance: ${balance:,.2f}")
        print(f"   📈 Total Return: {portfolio_performance['total_return']:+.2f}%")
        print(f"   ✅ Winning Trades: {portfolio_performance['winning_trades']}")
        print(f"   ❌ Losing Trades: {portfolio_performance['losing_trades']}")

        return portfolio_performance

    def generate_backtest_report(self, backtest_results, portfolio_performance):
        """Generate comprehensive backtest report"""
        valid_results = {k: v for k, v in backtest_results.items() if 'metrics' in v}

        report = {
            'timestamp': datetime.now(),
            'backtest_results': backtest_results,
            'portfolio_performance': portfolio_performance,
            'summary': {
                'stocks_tested': len(valid_results),
                'avg_mape': np.mean([r['metrics']['MAPE'] for r in valid_results.values()]) if valid_results else 0,
                'avg_direction_accuracy': np.mean([r['metrics']['Direction_Accuracy'] for r in valid_results.values()]) if valid_results else 0,
                'portfolio_return': portfolio_performance['total_return'],
                'win_rate': (portfolio_performance['winning_trades'] /
                            (portfolio_performance['winning_trades'] + portfolio_performance['losing_trades']) * 100)
                if (portfolio_performance['winning_trades'] + portfolio_performance['losing_trades']) > 0 else 0
            }
        }

        return report


def quick_demo():
    """Quick demo of backtesting"""
    print("🎬 Backtesting Demo")

    try:
        from backend.improved_lstm import ImprovedLSTM

        engine = BacktestingEngine()

        results = engine.run_multiple_stocks_backtest(
            ImprovedLSTM,
            ['AAPL'],
            end_date='2024-10-01'
        )

        if results and any('metrics' in r for r in results.values()):
            print("\n✅ Backtest demo complete!")
            return results
        else:
            print("\n❌ Backtest demo failed!")
            return None

    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    quick_demo()