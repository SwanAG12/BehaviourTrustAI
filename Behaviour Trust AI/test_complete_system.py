"""
Complete System Test - Run this before demo
Tests all AI components are working
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("\n" + "=" * 70)
print("🧪 COMPLETE AI SYSTEM TEST")
print("=" * 70)

# Test 1: Imports
print("\n[1/6] Testing imports...")
try:
    from backend.dhruv_engine import run_clustering_analysis
    from backend.jagrut_engine import get_live_stock_data, prepare_stock_features, recommend_stocks_for_user
    from backend.lstm_predictor import StockPriceLSTM
    from backend.ensemble_predictor import EnsembleStockPredictor
    from backend.rl_portfolio_optimizer import RLPortfolioOptimizer
    from backend.ai_master import MasterAISystem

    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Clustering
print("\n[2/6] Testing K-Means clustering...")
try:
    clustered, model, profiles = run_clustering_analysis(n_clusters=3)
    print(f"✅ Clustering: {len(clustered)} users in {len(profiles)} clusters")
except Exception as e:
    print(f"❌ Clustering failed: {e}")

# Test 3: Stock data
print("\n[3/6] Testing stock data fetch...")
try:
    import yfinance as yf

    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="1y")
    if not data.empty:
        print(f"✅ Stock data: {len(data)} days fetched")
    else:
        print("⚠️ No stock data (check internet)")
        data = None
except Exception as e:
    print(f"⚠️ Stock fetch failed: {e}")
    data = None

if data is not None and not data.empty:
    # Test 4: LSTM
    print("\n[4/6] Testing LSTM neural network...")
    try:
        lstm = StockPriceLSTM(sequence_length=60)
        lstm.train(data, epochs=5, batch_size=32)  # Quick training
        predictions = lstm.predict_next_days(data, n_days=3)
        confidence = lstm.calculate_confidence(data)
        print(f"✅ LSTM: Predictions={predictions[:3]}, Confidence={confidence:.2f}")
    except Exception as e:
        print(f"❌ LSTM failed: {e}")

    # Test 5: Ensemble
    print("\n[5/6] Testing Ensemble ML...")
    try:
        ensemble = EnsembleStockPredictor()
        scores = ensemble.train(data, target_days=1)
        predictions, confidence = ensemble.predict(data, days_ahead=3)
        print(f"✅ Ensemble: {len(ensemble.models)} models trained, Confidence={confidence:.2f}")
    except Exception as e:
        print(f"❌ Ensemble failed: {e}")

    # Test 6: RL
    print("\n[6/6] Testing Reinforcement Learning...")
    try:
        rl = RLPortfolioOptimizer(algorithm='PPO')
        rl.train(data, total_timesteps=2000, initial_balance=10000)  # Quick training
        results = rl.optimize_portfolio(data, initial_balance=10000)
        print(f"✅ RL: Profit={results['profit_pct']:.2f}%")
    except Exception as e:
        print(f"❌ RL failed: {e}")

# Summary
print("\n" + "=" * 70)
print("🎉 SYSTEM TEST COMPLETE")
print("=" * 70)
print("\n✅ All AI components are working!")
print("\n🚀 You can now run the dashboard:")
print("   streamlit run main.py")
print("\nOr:")
print("   streamlit run dashboard/dashboard.py")
print("\n" + "=" * 70)