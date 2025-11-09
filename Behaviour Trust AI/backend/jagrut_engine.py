
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import yfinance as yf


def get_live_stock_data(symbols=None, period="6mo", interval="1d"):
    """
    Fetch live stock data from Yahoo Finance with expanded stock universe
    """
    if symbols is None:
        # Expanded list with more variety across sectors
        symbols = [
            # Tech Giants
            "AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "INTC", "ORCL",
            # E-commerce/Consumer Discretionary
            "AMZN", "TSLA", "NFLX", "DIS", "SBUX", "NKE",
            # Retail
            "COST", "WMT", "TGT", "HD", "LOW",
            # Finance
            "JPM", "BAC", "GS", "V", "MA", "AXP",
            # Healthcare
            "JNJ", "UNH", "PFE", "ABBV", "LLY", "TMO",
            # Energy
            "XOM", "CVX", "COP", "SLB",
            # Consumer Staples
            "PG", "KO", "PEP", "MCD", "PM",
            # Industrials
            "BA", "CAT", "GE", "MMM", "UPS",
            # Telecommunications
            "T", "VZ", "TMUS"
        ]

    print(f"📡 Fetching data for {len(symbols)} stocks...")

    try:
        data = yf.download(symbols, period=period, interval=interval, group_by="ticker", progress=False)

        if len(symbols) == 1:
            df = data.reset_index()
            df["Symbol"] = symbols[0]
            return df

        combined = []
        failed_symbols = []

        for sym in symbols:
            try:
                df = data[sym].reset_index()
                df["Symbol"] = sym

                # Only add if we have actual data
                if len(df) > 0 and not df['Close'].isna().all():
                    combined.append(df)
                else:
                    failed_symbols.append(sym)
            except (KeyError, AttributeError):
                failed_symbols.append(sym)
                continue

        if failed_symbols:
            print(f"⚠️ Could not fetch data for: {', '.join(failed_symbols)}")

        if not combined:
            raise ValueError("No valid stock data could be fetched")

        result = pd.concat(combined, ignore_index=True)
        print(f"✅ Fetched {len(result)} records for {len(combined)} stocks")
        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        return pd.DataFrame()


def prepare_stock_features(stock_df):
    """
    Calculate technical indicators with improved NaN handling
    """
    if stock_df.empty:
        raise ValueError("Stock dataframe is empty")

    if 'Close' not in stock_df.columns:
        raise ValueError("Must include 'Close' column")

    if 'Symbol' not in stock_df.columns:
        stock_df['Symbol'] = 'SPX'

    features_list = []
    skipped_stocks = []

    for symbol in stock_df['Symbol'].unique():
        symbol_data = stock_df[stock_df['Symbol'] == symbol].copy()

        # Need at least 30 days for rolling calculations
        if len(symbol_data) < 30:
            skipped_stocks.append(f"{symbol} (only {len(symbol_data)} days)")
            continue

        # Sort by date if available
        if 'Date' in symbol_data.columns:
            symbol_data = symbol_data.sort_values('Date')

        # Calculate technical indicators
        symbol_data['returns'] = symbol_data['Close'].pct_change().fillna(0)
        symbol_data['volatility'] = symbol_data['returns'].rolling(30).std().fillna(0)
        symbol_data['moving_avg'] = symbol_data['Close'].rolling(30).mean()

        # Better NaN handling for moving average
        symbol_data['moving_avg'] = symbol_data['moving_avg'].bfill().ffill()

        # Replace any remaining NaN with 0
        symbol_data = symbol_data.fillna(0)

        # Get latest values
        latest = symbol_data.iloc[-1]

        # Calculate mean values (more stable than latest)
        returns_mean = symbol_data['returns'].mean()
        volatility_mean = symbol_data['volatility'].mean()

        # Ensure no NaN values with safe defaults
        if pd.isna(returns_mean) or not np.isfinite(returns_mean):
            returns_mean = 0.0
        if pd.isna(volatility_mean) or not np.isfinite(volatility_mean):
            volatility_mean = 0.1  # Small positive default
        if pd.isna(latest['moving_avg']) or not np.isfinite(latest['moving_avg']):
            latest['moving_avg'] = latest['Close']

        # Only add if we have valid close price
        if pd.isna(latest['Close']) or not np.isfinite(latest['Close']):
            skipped_stocks.append(f"{symbol} (invalid close price)")
            continue

        features_list.append({
            'Symbol': symbol,
            'Close': float(latest['Close']),
            'returns': float(returns_mean),
            'volatility': float(volatility_mean),
            'moving_avg': float(latest['moving_avg']),
            'Volume': float(latest.get('Volume', 0))
        })

    if skipped_stocks:
        print(f"⚠️ Skipped {len(skipped_stocks)} stocks: {', '.join(skipped_stocks[:5])}")

    if not features_list:
        raise ValueError("No stocks had sufficient data for feature calculation")

    features_df = pd.DataFrame(features_list)

    # Verify no NaN before normalization
    nan_count = features_df[['returns', 'volatility', 'moving_avg']].isna().sum().sum()
    if nan_count > 0:
        print(f"⚠️ Found {nan_count} NaN values before normalization, cleaning...")

    # Replace any NaN with column means
    for col in ['returns', 'volatility', 'moving_avg']:
        if features_df[col].isna().any():
            col_mean = features_df[col].mean()
            if pd.isna(col_mean):
                # If all values are NaN, use defaults
                features_df[col] = 0.1 if col == 'volatility' else 0.0
            else:
                features_df[col] = features_df[col].fillna(col_mean)

    # Normalize features for similarity comparison
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features_df[['returns', 'volatility', 'moving_avg']])

    # Final NaN check after scaling
    if np.isnan(scaled_features).any():
        print("⚠️ Warning: NaN detected after scaling, replacing with 0")
        scaled_features = np.nan_to_num(scaled_features, nan=0.0)

    features_df[['returns', 'volatility', 'moving_avg']] = scaled_features

    print(f"✅ Prepared {len(features_df)} stocks successfully")

    return features_df


def recommend_stocks_for_user(user_profile, stock_features_df, top_n=5):
    """
    Generate personalized recommendations with diversity
    """
    if stock_features_df.empty:
        raise ValueError("Stock features dataframe is empty")

    # Extract user vector
    if isinstance(user_profile, dict):
        user_vector = np.array([
            user_profile['risk_preference'],
            user_profile['volatility_tolerance'],
            user_profile['investment_frequency']
        ]).reshape(1, -1)
    else:
        user_vector = np.array([
            user_profile['risk_preference'],
            user_profile['volatility_tolerance'],
            user_profile['investment_frequency']
        ]).reshape(1, -1)

    # Extract stock features
    stock_features = stock_features_df[['returns', 'volatility', 'moving_avg']].values

    # Calculate cosine similarity
    similarities = cosine_similarity(user_vector, stock_features)[0]

    # Add scores to dataframe
    recommendations = stock_features_df.copy()
    recommendations['score'] = similarities

    # DEBUG: Show all stocks and their scores
    print("\n🔍 All stock scores:")
    debug_df = recommendations[['Symbol', 'score', 'volatility', 'returns']].sort_values('score', ascending=False)
    print(debug_df.head(15).to_string(index=False))
    print(f"\n📊 Score range: {similarities.min():.4f} to {similarities.max():.4f}")

    # Sort by score
    recs_sorted = recommendations.sort_values('score', ascending=False).copy()

    # Apply diversity boost to avoid always getting same stocks
    if len(recs_sorted) > 1:
        top_symbol = recs_sorted.iloc[0]['Symbol']
        top_volatility = recs_sorted.iloc[0]['volatility']

        # Add diversity penalty/bonus based on similarity to top pick
        for idx in range(1, len(recs_sorted)):
            current_vol = recs_sorted.iloc[idx]['volatility']
            vol_diff = abs(current_vol - top_volatility)

            # Bonus for being different (encourages variety)
            diversity_bonus = vol_diff * 0.15

            # Update score
            recs_sorted.iloc[idx, recs_sorted.columns.get_loc('score')] += diversity_bonus

        # Re-sort after diversity adjustment
        recs_sorted = recs_sorted.sort_values('score', ascending=False)

        print(f"\n✨ Diversity boost applied (top pick: {top_symbol})")

    # Return top N
    top_recs = recs_sorted.head(top_n)
    print(f"\n🎯 Final recommendations: {', '.join(top_recs['Symbol'].tolist())}")

    return top_recs[['Symbol', 'Close', 'returns', 'volatility', 'moving_avg', 'score']]


def get_recommendations_with_reasoning(user_profile, stock_features_df, top_n=5):
    """
    Generate recommendations with explanations
    """
    recommendations = recommend_stocks_for_user(user_profile, stock_features_df, top_n)

    if isinstance(user_profile, dict):
        risk_level = user_profile['risk_preference']
        vol_tolerance = user_profile['volatility_tolerance']
    else:
        risk_level = user_profile['risk_preference']
        vol_tolerance = user_profile['volatility_tolerance']

    reasons = []
    for _, row in recommendations.iterrows():
        vol = row['volatility']
        ret = row['returns']
        score = row['score']

        # More detailed reasoning based on profile
        if risk_level < 0.4:  # Conservative
            if vol < 0.3:
                reason = f"Low volatility ({vol:.2f}), stable and safe"
            else:
                reason = f"Moderate risk, match score: {score:.2f}"
        elif risk_level < 0.7:  # Moderate
            reason = f"Balanced profile (vol: {vol:.2f}, returns: {ret:.2f})"
        else:  # Aggressive
            if ret > 0.6:
                reason = f"High growth potential, strong returns ({ret:.2f})"
            else:
                reason = f"Growth-oriented, volatility: {vol:.2f}"

        reasons.append(reason)

    recommendations['reasoning'] = reasons

    return recommendations


def calculate_trust_index(recommendations, user_profile):
    """
    Calculate confidence score (60-100)
    """
    if recommendations.empty:
        return 60.0

    # Base trust on average similarity score
    avg_score = recommendations['score'].mean()

    # Extract volatility tolerance
    if isinstance(user_profile, dict):
        vol_tolerance = user_profile['volatility_tolerance']
    else:
        vol_tolerance = user_profile['volatility_tolerance']

    # Check volatility alignment
    avg_volatility = recommendations['volatility'].mean()
    vol_alignment = 1 - abs(vol_tolerance - avg_volatility)

    # Diversity factor (more diverse = slightly higher trust)
    score_std = recommendations['score'].std()
    diversity_factor = min(score_std * 0.5, 0.1)  # Cap at 0.1

    # Combined trust index
    trust_index = (avg_score * 0.6 + vol_alignment * 0.3 + diversity_factor * 0.1) * 100

    # Clip between 60-99
    trust_index = np.clip(trust_index, 60, 99)

    return trust_index


def bulk_recommendations(features_df, stock_df, top_n=5):
    """
    Generate recommendations for multiple users
    """
    stock_features = prepare_stock_features(stock_df)
    recommendations = []

    for idx, user in features_df.iterrows():
        try:
            top_stocks = recommend_stocks_for_user(user, stock_features, top_n=top_n)

            for _, stock in top_stocks.iterrows():
                recommendations.append({
                    'user_id': user.get('user_id', f'user_{idx}'),
                    'cluster': user.get('cluster', None),
                    'recommended_stock': stock['Symbol'],
                    'score': float(stock['score'])
                })
        except Exception as e:
            print(f"⚠️ Failed for user {user.get('user_id', idx)}: {e}")
            continue

    return pd.DataFrame(recommendations)


def evaluate_recommendations(rec_df, trades_df):
    """
    Evaluate recommendation quality against actual trades
    """
    if rec_df.empty or trades_df.empty:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    # Get actual trades per user
    actual_trades = trades_df.groupby('user_id')['stock_symbol'].apply(list).to_dict()

    y_true = []
    y_pred = []

    for _, row in rec_df.iterrows():
        recommended = row['recommended_stock']
        user_actual = actual_trades.get(row['user_id'], [])

        # Check if recommended stock matches actual trades
        y_true.append(1 if recommended in user_actual else 0)
        y_pred.append(1)

    # Calculate metrics
    tp = sum(y_true)
    fp = len(y_pred) - tp
    fn = 0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }