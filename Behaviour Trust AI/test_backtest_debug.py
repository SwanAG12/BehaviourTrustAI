"""
Debug script to test backtesting
Save this as test_backtest_debug.py and run it
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.backtesting_engine import BacktestingEngine
from backend.improved_lstm import ImprovedLSTM
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

print("=" * 70)
print("🔍 DEBUGGING BACKTEST")
print("=" * 70)

# Test 1: Check if we can fetch data
print("\n1️⃣ Testing data fetch...")
try:
    end_date = datetime(2024, 10, 1)  # October 1, 2024
    test_start = end_date - timedelta(days=10)
    train_start = test_start - timedelta(days=140)

    print(f"   Fetching data from {train_start.date()} to {end_date.date()}")

    ticker = yf.Ticker('AAPL')
    data = ticker.history(start=train_start, end=end_date + timedelta(days=1))

    if data.empty:
        print("   ❌ No data returned!")
    else:
        print(f"   ✅ Got {len(data)} days of data")
        print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")

        # Convert to expected format
        data = data.reset_index()
        data['Symbol'] = 'AAPL'
        data['Date'] = pd.to_datetime(data['Date'])

        # Split
        train_data = data[data['Date'] < test_start].copy()
        test_data = data[data['Date'] >= test_start].copy()

        print(f"   Train data: {len(train_data)} days")
        print(f"   Test data: {len(test_data)} days")

        if len(train_data) < 60:
            print(f"   ❌ Not enough training data! Need 60+, got {len(train_data)}")
        else:
            print(f"   ✅ Sufficient training data")

            # Test 2: Try to train model
            print("\n2️⃣ Testing model training...")
            try:
                model = ImprovedLSTM(sequence_length=60)

                # Check if build_model exists
                if not hasattr(model, 'build_model'):
                    print("   ❌ Model missing build_model() method!")
                else:
                    print("   ✅ build_model() method exists")

                    model.build_model(input_shape=(60, 1))
                    print("   ✅ Model built successfully")

                    # Try training
                    print("   Training model (this may take a minute)...")
                    model.train(train_data, epochs=5, batch_size=32, verbose=0)
                    print("   ✅ Model trained successfully")

                    # Test 3: Try predictions
                    print("\n3️⃣ Testing predictions...")
                    try:
                        predictions = model.predict_next_days(train_data, n_days=len(test_data))
                        print(f"   ✅ Generated {len(predictions)} predictions")
                        print(f"   Prediction range: ${min(predictions):.2f} - ${max(predictions):.2f}")

                        actual = test_data['Close'].values
                        print(f"   Actual range: ${min(actual):.2f} - ${max(actual):.2f}")

                        # Test 4: Calculate metrics
                        print("\n4️⃣ Testing metrics calculation...")
                        try:
                            from sklearn.metrics import mean_absolute_error
                            import numpy as np

                            min_len = min(len(predictions), len(actual))
                            predictions = predictions[:min_len]
                            actual = actual[:min_len]

                            mae = mean_absolute_error(actual, predictions)
                            mape = np.mean(np.abs((actual - predictions) / actual)) * 100

                            print(f"   ✅ MAE: ${mae:.2f}")
                            print(f"   ✅ MAPE: {mape:.2f}%")

                            print("\n" + "=" * 70)
                            print("✅ ALL TESTS PASSED!")
                            print("=" * 70)
                            print("\nThe backtesting should work. The issue might be:")
                            print("1. Date selection in dashboard")
                            print("2. Dashboard not using updated files")
                            print("3. Streamlit cache issue")
                            print("\nTry: streamlit run dashboard/dashboard.py --server.enableCORS false")

                        except Exception as e:
                            print(f"   ❌ Metrics calculation failed: {e}")
                            import traceback

                            traceback.print_exc()

                    except Exception as e:
                        print(f"   ❌ Prediction failed: {e}")
                        import traceback

                        traceback.print_exc()

            except Exception as e:
                print(f"   ❌ Model training failed: {e}")
                import traceback

                traceback.print_exc()

except Exception as e:
    print(f"   ❌ Data fetch failed: {e}")
    import traceback

    traceback.print_exc()

print("\n" + "=" * 70)
print("🔍 DEBUG COMPLETE")
print("=" * 70)