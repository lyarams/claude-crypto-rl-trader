"""
Module pour récupérer et préparer les données de trading
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List
import ta


class DataLoader:
    """Classe pour charger et préparer les données de trading."""

    def __init__(self, exchange_name: str = 'binance'):
        """
        Initialise le data loader.

        Args:
            exchange_name: Nom de l'exchange (binance, coinbase, kraken, etc.)
        """
        self.exchange_name = exchange_name
        self.exchange = getattr(ccxt, exchange_name)({
            'enableRateLimit': True,
        })

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1h',
        since: Optional[datetime] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Récupère les données OHLCV depuis l'exchange.

        Args:
            symbol: Paire de trading (ex: 'BTC/USDT')
            timeframe: Période (1m, 5m, 15m, 1h, 4h, 1d)
            since: Date de début
            limit: Nombre maximum de bougies

        Returns:
            DataFrame avec colonnes: timestamp, open, high, low, close, volume
        """
        if since is None:
            since = datetime.now() - timedelta(days=30)

        since_timestamp = int(since.timestamp() * 1000)

        print(f"Fetching {symbol} data from {self.exchange_name}...")

        all_ohlcv = []
        current_since = since_timestamp

        while True:
            ohlcv = self.exchange.fetch_ohlcv(
                symbol,
                timeframe,
                since=current_since,
                limit=limit
            )

            if not ohlcv:
                break

            all_ohlcv.extend(ohlcv)

            # Vérifier si on a atteint la fin
            if len(ohlcv) < limit:
                break

            # Mettre à jour le timestamp pour la prochaine requête
            current_since = ohlcv[-1][0] + 1

            # Limite de sécurité
            if len(all_ohlcv) > 100000:
                break

        df = pd.DataFrame(
            all_ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )

        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.set_index('timestamp')

        print(f"Fetched {len(df)} candles")

        return df

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ajoute des indicateurs techniques au DataFrame.

        Args:
            df: DataFrame avec colonnes OHLCV

        Returns:
            DataFrame enrichi avec indicateurs techniques
        """
        df = df.copy()

        # RSI (Relative Strength Index)
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()

        # MACD
        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()

        # Bollinger Bands
        bollinger = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
        df['bb_high'] = bollinger.bollinger_hband()
        df['bb_mid'] = bollinger.bollinger_mavg()
        df['bb_low'] = bollinger.bollinger_lband()

        # Moving Averages
        df['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()
        df['sma_50'] = ta.trend.SMAIndicator(df['close'], window=50).sma_indicator()
        df['ema_12'] = ta.trend.EMAIndicator(df['close'], window=12).ema_indicator()
        df['ema_26'] = ta.trend.EMAIndicator(df['close'], window=26).ema_indicator()

        # ATR (Average True Range)
        df['atr'] = ta.volatility.AverageTrueRange(
            df['high'], df['low'], df['close'], window=14
        ).average_true_range()

        # Stochastic
        stoch = ta.momentum.StochasticOscillator(
            df['high'], df['low'], df['close'], window=14, smooth_window=3
        )
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()

        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-9)

        # OBV (On-Balance Volume)
        df['obv'] = ta.volume.OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()

        # ADX (Average Directional Index)
        df['adx'] = ta.trend.ADXIndicator(
            df['high'], df['low'], df['close'], window=14
        ).adx()

        # CCI (Commodity Channel Index)
        df['cci'] = ta.trend.CCIIndicator(
            df['high'], df['low'], df['close'], window=20
        ).cci()

        # Williams %R
        df['williams_r'] = ta.momentum.WilliamsRIndicator(
            df['high'], df['low'], df['close'], lbp=14
        ).williams_r()

        # Supprimer les NaN
        df = df.dropna()

        return df

    def prepare_data(
        self,
        symbol: str,
        timeframe: str = '1h',
        since: Optional[datetime] = None,
        limit: int = 1000,
        train_split: float = 0.8
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prépare les données pour l'entraînement et le test.

        Args:
            symbol: Paire de trading
            timeframe: Période
            since: Date de début
            limit: Limite de bougies
            train_split: Proportion pour l'entraînement

        Returns:
            Tuple (train_df, test_df)
        """
        # Récupérer les données
        df = self.fetch_ohlcv(symbol, timeframe, since, limit)

        # Ajouter les indicateurs
        df = self.add_technical_indicators(df)

        # Split train/test
        split_idx = int(len(df) * train_split)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        print(f"Training data: {len(train_df)} samples")
        print(f"Testing data: {len(test_df)} samples")

        return train_df, test_df

    def get_live_data(
        self,
        symbol: str,
        timeframe: str = '1h',
        lookback_periods: int = 100
    ) -> pd.DataFrame:
        """
        Récupère les données les plus récentes pour le trading en direct.

        Args:
            symbol: Paire de trading
            timeframe: Période
            lookback_periods: Nombre de périodes à récupérer

        Returns:
            DataFrame avec données récentes et indicateurs
        """
        df = self.fetch_ohlcv(symbol, timeframe, limit=lookback_periods)
        df = self.add_technical_indicators(df)

        return df

    def normalize_data(self, df: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
        """
        Normalise les données.

        Args:
            df: DataFrame à normaliser
            method: Méthode de normalisation ('minmax' ou 'zscore')

        Returns:
            DataFrame normalisé
        """
        df = df.copy()

        if method == 'minmax':
            for col in df.columns:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val - min_val > 0:
                    df[col] = (df[col] - min_val) / (max_val - min_val)

        elif method == 'zscore':
            for col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std

        return df


class MarketDataStream:
    """Classe pour streamer les données de marché en temps réel."""

    def __init__(self, exchange_name: str = 'binance'):
        self.exchange_name = exchange_name
        self.exchange = getattr(ccxt, exchange_name)({
            'enableRateLimit': True,
        })
        self.data_loader = DataLoader(exchange_name)

    def stream_ticker(self, symbol: str):
        """
        Stream le ticker en temps réel.

        Args:
            symbol: Paire de trading

        Yields:
            Dict avec les données du ticker
        """
        while True:
            try:
                ticker = self.exchange.fetch_ticker(symbol)
                yield ticker
            except Exception as e:
                print(f"Error fetching ticker: {e}")
                continue

    def get_current_signal_data(
        self,
        symbol: str,
        timeframe: str = '1h'
    ) -> pd.DataFrame:
        """
        Récupère les données nécessaires pour générer un signal.

        Args:
            symbol: Paire de trading
            timeframe: Période

        Returns:
            DataFrame préparé pour l'agent
        """
        return self.data_loader.get_live_data(symbol, timeframe)
