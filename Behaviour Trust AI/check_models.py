"""
Quick script to check if pre-trained models exist
"""

import os
import pickle
from datetime import datetime

models_dir = 'trained_models'

print("\n" + "=" * 70)
print("🔍 CHECKING FOR PRE-TRAINED AI MODELS")
print("=" * 70)

if not os.path.exists(models_dir):
    print(f"\n❌ No models directory found at: {models_dir}/")
    print("\n📚 To train models:")
    print("   python train_and_save_models.py")
    print("\n⏰ Training takes 10-15 minutes but only needs to be done once!")
else:
    print(f"\n✅ Models directory exists: {models_dir}/")

    # Check for metadata
    metadata_path = os.path.join(models_dir, 'metadata.pkl')

    if os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)

        print(f"\n📊 Model Information:")
        print(f"   Trained at: {metadata['trained_at']}")
        print(f"   Total stocks: {len(metadata['symbols'])}")
        print(f"   Symbols: {', '.join(metadata['symbols'])}")

        print(f"\n🤖 Models Found:")
        for symbol, info in metadata['models'].items():
            status = []
            if info['has_lstm']:
                status.append(f"LSTM ({info['lstm_confidence'] * 100:.1f}%)")
            if info['has_ensemble']:
                status.append(f"Ensemble ({info['ensemble_confidence'] * 100:.1f}%)")

            print(f"   {symbol}: {', '.join(status)}")

        print(f"\n✅ Pre-trained models are ready!")
        print(f"   Dashboard will load them instantly")

    else:
        print(f"\n⚠️ Models directory exists but no metadata found")
        print(f"   Re-run: python train_and_save_models.py")

print("\n" + "=" * 70)