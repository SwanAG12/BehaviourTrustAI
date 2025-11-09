"""
Portfolio Analyzer - FIXED
Analyzes holdings and gives SELL/HOLD recommendations
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

from .improved_lstm import ImprovedLSTM


class PortfolioAnalyzer:
    """
    Analyzes portfolio holdings
    Provides SELL/HOLD recommendations based on AI predictions
    """

    def __init__(self):
        self.trained_models = {}

    def get_current_price(self, symbol):
        """Get current stock price"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period='1d')
            if not data.empty:
                return float(data['Close'].iloc[-1])
            return None
        except:
            return None

    def analyze_holding(self, symbol, quantity, purchase_price):
        """
        Analyze a single holding

        Returns dict with:
        - Current status (profit/loss)
        - AI prediction
        - Recommendation (SELL/HOLD/STRONG SELL)
        - Reasoning
        """
        print(f"\n📊 Analyzing {symbol}...")

        try:
            # Get current price
            ticker = yf.Ticker(symbol)
            hist_data = ticker.history(period='6mo')

            if hist_data.empty or len(hist_data) < 100:
                return {
                    'symbol': symbol,
                    'quantity': quantity,
                    'purchase_price': purchase_price,
                    'current_price': purchase_price,
                    'error': 'Insufficient data'
                }

            # Prepare data
            hist_data = hist_data.reset_index()
            hist_data['Symbol'] = symbol
            hist_data['Date'] = pd.to_datetime(hist_data['Date'])

            # Handle timezone
            if hasattr(hist_data['Date'].dtype, 'tz') and hist_data['Date'].dtype.tz is not None:
                hist_data['Date'] = hist_data['Date'].dt.tz_localize(None)

            current_price = float(hist_data['Close'].iloc[-1])

            # Train model
            print(f"   Training AI model...")
            model = ImprovedLSTM(sequence_length=60)
            model.build_model()
            model.train(hist_data, epochs=15, batch_size=32, verbose=0)

            # Get predictions
            predictions = model.predict_next_days(hist_data, n_days=7)
            predicted_price = float(predictions[-1])
            confidence = model.calculate_confidence(hist_data)

            # Calculate metrics
            total_cost = quantity * purchase_price
            current_value = quantity * current_price
            profit = current_value - total_cost
            return_pct = (profit / total_cost) * 100

            expected_change = ((predicted_price - current_price) / current_price) * 100

            # Determine recommendation
            if expected_change < -5:
                recommendation = "STRONG SELL"
                reasoning = f"AI predicts {expected_change:.1f}% decline. Consider selling to avoid losses."
            elif expected_change < -2:
                recommendation = "SELL"
                reasoning = f"AI predicts {expected_change:.1f}% decline. May want to exit position."
            elif expected_change < 2:
                recommendation = "HOLD"
                reasoning = f"AI predicts minimal movement ({expected_change:+.1f}%). Hold current position."
            else:
                recommendation = "HOLD"
                reasoning = f"AI predicts {expected_change:+.1f}% growth. Keep holding for gains."

            # Risk level
            if abs(expected_change) < 2:
                risk_level = "Low"
            elif abs(expected_change) < 5:
                risk_level = "Medium"
            else:
                risk_level = "High"

            result = {
                'symbol': symbol,
                'quantity': quantity,
                'purchase_price': purchase_price,
                'current_price': current_price,
                'total_cost': total_cost,
                'current_value': current_value,
                'profit': profit,
                'return_pct': return_pct,
                'predicted_price': predicted_price,
                'expected_change_pct': expected_change,
                'confidence': confidence,
                'recommendation': recommendation,
                'reasoning': reasoning,
                'risk_level': risk_level
            }

            print(f"   ✅ {symbol}: {recommendation} ({expected_change:+.1f}%)")

            return result

        except Exception as e:
            print(f"   ❌ Error analyzing {symbol}: {e}")
            return {
                'symbol': symbol,
                'quantity': quantity,
                'purchase_price': purchase_price,
                'current_price': purchase_price,
                'error': str(e)
            }

    def analyze_full_portfolio(self, holdings):
        """
        Analyze complete portfolio

        Args:
            holdings: List of dicts with 'symbol', 'quantity', 'purchase_price'

        Returns:
            Dict with portfolio analysis
        """
        print("\n💼 Analyzing Full Portfolio...")
        print(f"   Holdings: {len(holdings)}")

        portfolio_analysis = {
            'holdings': [],
            'total_cost': 0,
            'total_value': 0,
            'total_profit': 0,
            'total_return_pct': 0
        }

        for holding in holdings:
            symbol = holding['symbol']
            quantity = holding['quantity']
            purchase_price = holding['purchase_price']

            analysis = self.analyze_holding(symbol, quantity, purchase_price)
            portfolio_analysis['holdings'].append(analysis)

            if 'error' not in analysis:
                portfolio_analysis['total_cost'] += analysis['total_cost']
                portfolio_analysis['total_value'] += analysis['current_value']

        portfolio_analysis['total_profit'] = portfolio_analysis['total_value'] - portfolio_analysis['total_cost']

        if portfolio_analysis['total_cost'] > 0:
            portfolio_analysis['total_return_pct'] = (
                portfolio_analysis['total_profit'] / portfolio_analysis['total_cost']
            ) * 100

        print(f"\n✅ Portfolio Analysis Complete!")
        print(f"   Total Value: ${portfolio_analysis['total_value']:,.2f}")
        print(f"   Total Return: {portfolio_analysis['total_return_pct']:+.2f}%")

        return portfolio_analysis