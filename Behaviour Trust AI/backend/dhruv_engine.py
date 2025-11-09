import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

def prepare_stock_data(df):
    df = df.dropna(subset=['Close'])
    df['Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Return'].rolling(window=5).std()
    df = df.dropna()
    return df

def generate_user_trades(num_users=20):
    np.random.seed(42)
    users = []
    for user_id in range(num_users):
        trades = {
            'user_id': user_id,
            'avg_trade_size': np.random.uniform(500, 5000),
            'trade_frequency': np.random.randint(5, 100),
            'risk_preference': np.random.uniform(0, 1),
            'volatility_tolerance': np.random.uniform(0.1, 1)
        }
        users.append(trades)
    return pd.DataFrame(users)

def extract_behavioral_features(trades_df):
    trades_df['investment_frequency'] = trades_df['trade_frequency'] / 12
    trades_df['risk_adjusted_score'] = trades_df['risk_preference'] / (trades_df['volatility_tolerance'] + 0.01)
    return trades_df

def find_optimal_clusters(df, max_k=6):
    sse = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(df)
        sse.append(km.inertia_)
    return sse

def apply_kmeans(df, n_clusters=3):
    km = KMeans(n_clusters=n_clusters, random_state=42)
    df['cluster'] = km.fit_predict(df)
    return df, km

def profile_clusters(df):
    return df.groupby('cluster').mean().reset_index()


def run_clustering_analysis(user_data=None, n_clusters=3):
    """
    Main function to run complete clustering pipeline

    Args:
        user_data: Optional DataFrame with user features
        n_clusters: Number of clusters to create

    Returns:
        tuple: (clustered_users_df, kmeans_model, profiles_df)
    """
    import pandas as pd
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    # Generate synthetic users if none provided
    if user_data is None:
        np.random.seed(42)
        n_users = 100
        profiles_list = ['conservative', 'moderate', 'aggressive']

        users = []
        for i in range(n_users):
            profile = np.random.choice(profiles_list)

            if profile == 'conservative':
                risk = np.random.uniform(0.1, 0.4)
                vol = np.random.uniform(0.1, 0.4)
                freq = np.random.uniform(0.1, 0.3)
            elif profile == 'moderate':
                risk = np.random.uniform(0.4, 0.7)
                vol = np.random.uniform(0.4, 0.7)
                freq = np.random.uniform(0.3, 0.6)
            else:
                risk = np.random.uniform(0.7, 1.0)
                vol = np.random.uniform(0.7, 1.0)
                freq = np.random.uniform(0.6, 1.0)

            users.append({
                'user_id': f'user_{i + 1:04d}',
                'risk_preference': risk,
                'volatility_tolerance': vol,
                'investment_frequency': freq,
                'num_stocks': np.random.randint(1, 10),
                'total_trades': np.random.randint(5, 100)
            })

        user_data = pd.DataFrame(users)

    # Apply K-Means clustering
    feature_cols = ['risk_preference', 'volatility_tolerance', 'investment_frequency']
    X = user_data[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    user_data['cluster'] = cluster_labels

    # Create cluster profiles
    profiles = user_data.groupby('cluster')[feature_cols].mean().reset_index()
    profiles['num_users'] = user_data.groupby('cluster').size().values

    # Add descriptive names
    cluster_names = []
    for _, row in profiles.iterrows():
        risk = row['risk_preference']
        vol = row['volatility_tolerance']

        if risk < 0.4 and vol < 0.4:
            name = "🛡️ Conservative"
        elif risk < 0.7 and vol < 0.7:
            name = "⚖️ Moderate"
        else:
            name = "🚀 Aggressive"

        cluster_names.append(name)

    profiles['cluster_name'] = cluster_names

    print(f"✅ Clustering complete! Created {n_clusters} clusters with {len(user_data)} users")

    return user_data, kmeans, profiles