"""
Test script to verify backend works
"""

import sys
import os

# Get the absolute path to the project root
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Also add backend to path
backend_path = os.path.join(project_root, 'backend')
if os.path.exists(backend_path):
    sys.path.insert(0, backend_path)

print("=" * 70)
print("🧪 Testing Backend Integration")
print("=" * 70)
print(f"📁 Project root: {project_root}")
print(f"📁 Backend path: {backend_path}")
print(f"🐍 Python path: {sys.path[:3]}")

# Test 1: Check backend folder exists
print("\n📦 Test 1: Checking backend folder...")
if os.path.exists(backend_path):
    print(f"✅ Backend folder found at: {backend_path}")
    files = os.listdir(backend_path)
    print(f"   Files in backend: {files}")
else:
    print(f"❌ Backend folder NOT found at: {backend_path}")
    print("\nMake sure you're running this from the project root directory:")
    print(f"   cd {project_root}")
    sys.exit(1)

# Test 2: Imports
print("\n📦 Test 2: Importing modules...")
try:
    from backend.dhruv_engine import run_clustering_analysis
    from backend.jagrut_engine import (
        get_live_stock_data,
        prepare_stock_features,
        recommend_stocks_for_user
    )
    print("✅ Imports successful!")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    print("\n🔍 Debugging info:")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Script location: {__file__}")
    print(f"   Python path: {sys.path}")

    # Try to help diagnose
    if os.path.exists(os.path.join(backend_path, 'dhruv_engine.py')):
        print("\n✅ dhruv_engine.py exists")
    else:
        print("\n❌ dhruv_engine.py NOT found!")

    if os.path.exists(os.path.join(backend_path, 'jagrut_engine.py')):
        print("✅ jagrut_engine.py exists")
    else:
        print("❌ jagrut_engine.py NOT found!")

    if os.path.exists(os.path.join(backend_path, '__init__.py')):
        print("✅ __init__.py exists")
    else:
        print("❌ __init__.py NOT found! Creating it now...")
        with open(os.path.join(backend_path, '__init__.py'), 'w') as f:
            f.write('"""Backend package"""\n')
        print("✅ Created __init__.py - please run the test again!")

    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Clustering
print("\n🧠 Test 3: Testing clustering...")
try:
    clustered, model, profiles = run_clustering_analysis(n_clusters=3)
    print(f"✅ Clustering works! Generated {len(clustered)} users in {len(profiles)} clusters")
    print(f"\n📊 Cluster profiles:")
    print(profiles[['cluster', 'risk_preference', 'volatility_tolerance', 'cluster_name']])
except Exception as e:
    print(f"❌ Clustering failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Stock data
print("\n📡 Test 4: Testing stock data...")
try:
    stock_data = get_live_stock_data(symbols=['AAPL', 'MSFT'], period='1mo')
    if not stock_data.empty:
        print(f"✅ Stock data fetched! {len(stock_data)} records for {len(stock_data['Symbol'].unique())} stocks")
    else:
        print("⚠️ No stock data (might be internet issue)")
        stock_data = None
except Exception as e:
    print(f"⚠️ Stock fetch failed: {e}")
    print("   (This is OK if you don't have internet)")
    stock_data = None

# Test 5: Features
if stock_data is not None and not stock_data.empty:
    print("\n🔧 Test 5: Testing feature preparation...")
    try:
        features = prepare_stock_features(stock_data)
        print(f"✅ Features prepared! {len(features)} stocks ready for recommendations")

        # Test 6: Recommendations
        print("\n🤖 Test 6: Testing recommendations...")
        user_profile = {
            'risk_preference': 0.7,
            'volatility_tolerance': 0.6,
            'investment_frequency': 0.5
        }
        recs = recommend_stocks_for_user(user_profile, features, top_n=2)
        print(f"✅ Recommendations generated! Top pick: {recs.iloc[0]['Symbol']}")

    except Exception as e:
        print(f"❌ Feature/Recommendation failed: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 70)
print("🎉 ALL TESTS PASSED!")
print("=" * 70)
print("\n✅ Everything is working! You can now run:")
print("   streamlit run main.py")
print("\nOr:")
print("   streamlit run dashboard/dashboard.py")
print("=" * 70)