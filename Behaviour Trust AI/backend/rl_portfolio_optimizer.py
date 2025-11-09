"""
Reinforcement Learning Portfolio Optimization
Uses Deep Q-Learning (DQN) to learn optimal trading strategies
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
import os


class StockTradingEnv(gym.Env):
    """
    Custom Gym Environment for Stock Trading

    State: Current portfolio, stock prices, technical indicators
    Actions: Buy, Sell, Hold for each stock
    Reward: Portfolio value change
    """

    def __init__(self, stock_data, initial_balance=10000):
        super(StockTradingEnv, self).__init__()

        self.stock_data = stock_data
        self.initial_balance = initial_balance
        self.current_step = 0

        # Get unique stocks
        if 'Symbol' in stock_data.columns:
            self.stocks = stock_data['Symbol'].unique()
            self.n_stocks = len(self.stocks)
        else:
            self.stocks = ['STOCK']
            self.n_stocks = 1

        # Action space: Buy (0), Hold (1), Sell (2) for each stock
        self.action_space = spaces.MultiDiscrete([3] * self.n_stocks)

        # Observation space: balance + holdings + prices + indicators
        # [balance, stock1_holdings, ..., stockN_holdings, stock1_price, ..., stockN_price, indicators...]
        obs_size = 1 + self.n_stocks * 2 + self.n_stocks * 5  # balance + holdings + prices + 5 indicators per stock
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        # Initialize state
        self.balance = initial_balance
        self.holdings = {stock: 0 for stock in self.stocks}
        self.portfolio_value_history = []

    def _get_observation(self):
        """Get current state observation"""
        obs = [self.balance]

        # Add holdings
        for stock in self.stocks:
            obs.append(self.holdings[stock])

        # Add current prices and indicators
        for stock in self.stocks:
            if self.n_stocks == 1:
                stock_data = self.stock_data.iloc[self.current_step]
            else:
                stock_data = self.stock_data[
                    (self.stock_data['Symbol'] == stock)
                ].iloc[self.current_step] if self.current_step < len(self.stock_data) else self.stock_data.iloc[-1]

            price = stock_data['Close']
            obs.append(price)

            # Simple indicators
            if self.current_step > 5:
                returns = (price - self.stock_data.iloc[self.current_step - 1]['Close']) / \
                          self.stock_data.iloc[self.current_step - 1]['Close']
            else:
                returns = 0

            obs.extend([
                returns,  # Daily return
                price / 100,  # Normalized price
                self.holdings[stock] * price / 10000,  # Position value
                min(self.current_step / 100, 1.0),  # Time progress
                0.5  # Dummy indicator
            ])

        return np.array(obs, dtype=np.float32)

    def _get_current_prices(self):
        """Get current prices for all stocks"""
        prices = {}

        if self.n_stocks == 1:
            prices[self.stocks[0]] = self.stock_data.iloc[self.current_step]['Close']
        else:
            for stock in self.stocks:
                stock_data = self.stock_data[self.stock_data['Symbol'] == stock]
                if self.current_step < len(stock_data):
                    prices[stock] = stock_data.iloc[self.current_step]['Close']
                else:
                    prices[stock] = stock_data.iloc[-1]['Close']

        return prices

    def _calculate_portfolio_value(self):
        """Calculate total portfolio value"""
        prices = self._get_current_prices()

        holdings_value = sum(
            self.holdings[stock] * prices[stock]
            for stock in self.stocks
        )

        return self.balance + holdings_value

    def step(self, action):
        """Execute one trading step"""
        prices = self._get_current_prices()

        # Execute actions for each stock
        for i, stock in enumerate(self.stocks):
            stock_action = action[i]
            price = prices[stock]

            if stock_action == 0:  # Buy
                # Buy 1 share if we can afford it
                if self.balance >= price:
                    self.holdings[stock] += 1
                    self.balance -= price

            elif stock_action == 2:  # Sell
                # Sell 1 share if we have it
                if self.holdings[stock] > 0:
                    self.holdings[stock] -= 1
                    self.balance += price

            # stock_action == 1 is Hold (do nothing)

        # Move to next step
        self.current_step += 1

        # Calculate reward (change in portfolio value)
        current_value = self._calculate_portfolio_value()
        self.portfolio_value_history.append(current_value)

        if len(self.portfolio_value_history) > 1:
            reward = current_value - self.portfolio_value_history[-2]
        else:
            reward = 0

        # Check if done
        done = self.current_step >= len(self.stock_data) - 1

        # Get new observation
        obs = self._get_observation()

        # Additional info
        info = {
            'portfolio_value': current_value,
            'balance': self.balance,
            'holdings': self.holdings.copy()
        }

        return obs, reward, done, False, info

    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)

        self.balance = self.initial_balance
        self.holdings = {stock: 0 for stock in self.stocks}
        self.current_step = 0
        self.portfolio_value_history = [self.initial_balance]

        return self._get_observation(), {}

    def render(self):
        """Render environment (optional)"""
        print(f"Step: {self.current_step}")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Holdings: {self.holdings}")
        print(f"Portfolio Value: ${self._calculate_portfolio_value():.2f}")


class RLPortfolioOptimizer:
    """
    Reinforcement Learning agent for portfolio optimization

    Uses PPO (Proximal Policy Optimization) algorithm
    """

    def __init__(self, algorithm='PPO'):
        self.algorithm = algorithm
        self.model = None
        self.env = None
        self.is_trained = False

    def create_env(self, stock_data, initial_balance=10000):
        """Create trading environment"""
        self.env = StockTradingEnv(stock_data, initial_balance)
        return self.env

    def train(self, stock_data, total_timesteps=50000, initial_balance=10000):
        """
        Train RL agent

        Args:
            stock_data: Historical stock data
            total_timesteps: Training iterations
            initial_balance: Starting portfolio value

        Returns:
            Training info
        """
        print(f"\n🤖 Training Reinforcement Learning Agent...")
        print(f"   Algorithm: {self.algorithm}")
        print(f"   Timesteps: {total_timesteps}")
        print(f"   Initial Balance: ${initial_balance}")

        # Create environment
        env = self.create_env(stock_data, initial_balance)
        vec_env = DummyVecEnv([lambda: env])

        # Create model
        if self.algorithm == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                vec_env,
                verbose=1,
                learning_rate=0.0003,
                n_steps=2048,
                batch_size=64,
                n_epochs=10
            )
        elif self.algorithm == 'DQN':
            self.model = DQN(
                'MlpPolicy',
                vec_env,
                verbose=1,
                learning_rate=0.0001,
                buffer_size=10000,
                learning_starts=1000
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

        # Train
        print("\n🎯 Training started...")
        self.model.learn(total_timesteps=total_timesteps)

        self.is_trained = True

        print(f"\n✅ RL Agent trained!")

        return {'algorithm': self.algorithm, 'timesteps': total_timesteps}

    def optimize_portfolio(self, stock_data, initial_balance=10000):
        """
        Use trained agent to optimize portfolio

        Args:
            stock_data: Stock data to trade on
            initial_balance: Starting balance

        Returns:
            actions: Trading actions
            portfolio_value: Final portfolio value
            trades: Trade history
        """
        if not self.is_trained:
            raise ValueError("Agent must be trained first!")

        print(f"\n📊 Running Portfolio Optimization...")

        # Create test environment
        env = self.create_env(stock_data, initial_balance)

        obs, _ = env.reset()
        done = False

        actions_history = []
        portfolio_values = []
        trades = []

        while not done:
            # Get action from trained agent
            action, _ = self.model.predict(obs, deterministic=True)

            # Execute action
            obs, reward, done, truncated, info = env.step(action)

            actions_history.append(action)
            portfolio_values.append(info['portfolio_value'])

            # Record significant trades
            if reward != 0:
                trades.append({
                    'step': len(actions_history),
                    'action': action,
                    'portfolio_value': info['portfolio_value'],
                    'reward': reward
                })

        final_value = portfolio_values[-1]
        profit = final_value - initial_balance
        profit_pct = (profit / initial_balance) * 100

        print(f"\n✅ Optimization Complete!")
        print(f"   Initial: ${initial_balance:,.2f}")
        print(f"   Final: ${final_value:,.2f}")
        print(f"   Profit: ${profit:,.2f} ({profit_pct:+.2f}%)")

        return {
            'actions': actions_history,
            'portfolio_values': portfolio_values,
            'trades': trades,
            'final_value': final_value,
            'profit': profit,
            'profit_pct': profit_pct
        }

    def get_trading_recommendation(self, current_state):
        """
        Get trading recommendation for current market state

        Args:
            current_state: Current market observation

        Returns:
            action: Recommended action
        """
        if not self.is_trained:
            return None

        action, _ = self.model.predict(current_state, deterministic=True)

        # Interpret action
        action_names = ['Buy', 'Hold', 'Sell']
        recommendations = [action_names[a] for a in action]

        return recommendations

    def save_agent(self, filepath='models/rl_agent'):
        """Save trained agent"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else 'models', exist_ok=True)
        self.model.save(filepath)
        print(f"✅ RL Agent saved to {filepath}")

    def load_agent(self, filepath='models/rl_agent'):
        """Load trained agent"""
        if self.algorithm == 'PPO':
            self.model = PPO.load(filepath)
        elif self.algorithm == 'DQN':
            self.model = DQN.load(filepath)

        self.is_trained = True
        print(f"✅ RL Agent loaded from {filepath}")


def quick_demo():
    """Quick demo of RL portfolio optimization"""
    import yfinance as yf

    print("🎬 RL Portfolio Optimization Demo")
    print("=" * 70)

    # Fetch data
    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="1y")

    if data.empty:
        print("❌ Could not fetch data")
        return

    # Train RL agent (reduced timesteps for quick demo)
    agent = RLPortfolioOptimizer(algorithm='PPO')
    agent.train(data, total_timesteps=10000, initial_balance=10000)

    # Test optimization
    results = agent.optimize_portfolio(data, initial_balance=10000)

    print(f"\n📈 Performance:")
    print(f"   Trades executed: {len(results['trades'])}")
    print(f"   Max portfolio value: ${max(results['portfolio_values']):,.2f}")


if __name__ == "__main__":
    quick_demo()