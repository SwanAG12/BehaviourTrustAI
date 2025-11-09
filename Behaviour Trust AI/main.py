"""
Main Entry Point for Behavior & Trust-Aware Investment AI
Run with: streamlit run main.py
"""

import sys
import os

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

print("=" * 70)
print("🚀 Starting Behavior & Trust-Aware Investment AI")
print("=" * 70)
print(f"📁 Working directory: {current_dir}")
print(f"🐍 Python: {sys.version}")
print("=" * 70)

# Verify backend exists
backend_path = os.path.join(current_dir, 'backend')
dashboard_path = os.path.join(current_dir, 'dashboard')

if not os.path.exists(backend_path):
    print(f"❌ ERROR: 'backend' directory not found at {backend_path}")
    print("\nPlease ensure your project structure is correct.")
    sys.exit(1)

if not os.path.exists(dashboard_path):
    print(f"❌ ERROR: 'dashboard' directory not found at {dashboard_path}")
    sys.exit(1)

print("✅ Backend folder found")
print("✅ Dashboard folder found")
print("\n🎯 Launching Streamlit dashboard...\n")

# Import and run the dashboard
import subprocess

dashboard_file = os.path.join(dashboard_path, 'dashboard.py')

if os.path.exists(dashboard_file):
    result = subprocess.run([
        sys.executable, '-m', 'streamlit', 'run', dashboard_file
    ])
    sys.exit(result.returncode)
else:
    print(f"❌ ERROR: dashboard.py not found at {dashboard_file}")
    print("\nTrying to import dashboard directly...")

    # Fallback: try to import
    try:
        from dashboard import dashboard
    except ImportError as e:
        print(f"❌ Could not import dashboard: {e}")
        sys.exit(1)