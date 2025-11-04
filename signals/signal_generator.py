"""
Générateur de signaux de trading en temps réel
"""

import time
from datetime import datetime
from typing import Dict, Optional
import numpy as np
import pandas as pd
from enum import Enum


class Signal(Enum):
    """Énumération des signaux de trading."""
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


class SignalGenerator:
    """
    Génère des signaux de trading en utilisant un agent RL entraîné.
    """

    def __init__(
        self,
        agent,
        data_loader,
        symbol: str,
        timeframe: str = '1h',
        confidence_threshold: float = 0.7,
        use_ensemble: bool = False
    ):
        """
        Initialise le générateur de signaux.

        Args:
            agent: Agent RL entraîné (ou EnsembleAgent)
            data_loader: DataLoader pour récupérer les données
            symbol: Paire de trading
            timeframe: Période
            confidence_threshold: Seuil de confiance pour les signaux
            use_ensemble: Utiliser un ensemble d'agents
        """
        self.agent = agent
        self.data_loader = data_loader
        self.symbol = symbol
        self.timeframe = timeframe
        self.confidence_threshold = confidence_threshold
        self.use_ensemble = use_ensemble

        self.last_signal = None
        self.last_signal_time = None
        self.signal_history = []

    def generate_signal(self, deterministic: bool = True) -> Dict:
        """
        Génère un signal de trading.

        Args:
            deterministic: Mode déterministe

        Returns:
            Dict avec le signal et les informations associées
        """
        # Récupérer les données récentes
        df = self.data_loader.get_live_data(self.symbol, self.timeframe, lookback_periods=100)

        if len(df) < 10:
            return {
                'signal': Signal.HOLD,
                'confidence': 0.0,
                'timestamp': datetime.now(),
                'error': 'Insufficient data'
            }

        # Créer un environnement temporaire pour obtenir l'observation
        from environment import TradingEnv
        temp_env = TradingEnv(
            df=df,
            initial_balance=10000,
            commission=0.001,
            window_size=10
        )

        obs, _ = temp_env.reset()

        # Obtenir l'action de l'agent
        action, _ = self.agent.predict(obs, deterministic=deterministic)

        # Obtenir le prix actuel
        current_price = df.iloc[-1]['close']

        # Analyser les indicateurs techniques pour la confiance
        confidence = self._calculate_confidence(df, action)

        # Convertir l'action en signal
        signal = self._action_to_signal(action, confidence)

        # Créer le résultat
        result = {
            'signal': signal,
            'action': int(action),
            'confidence': confidence,
            'timestamp': datetime.now(),
            'price': current_price,
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'indicators': self._get_key_indicators(df)
        }

        # Enregistrer dans l'historique
        self.signal_history.append(result)
        self.last_signal = signal
        self.last_signal_time = result['timestamp']

        return result

    def _action_to_signal(self, action: int, confidence: float) -> Signal:
        """
        Convertit une action en signal.

        Args:
            action: Action de l'agent (0=HOLD, 1=BUY, 2=SELL)
            confidence: Niveau de confiance

        Returns:
            Signal correspondant
        """
        if action == 0:  # HOLD
            return Signal.HOLD

        elif action == 1:  # BUY
            if confidence >= 0.8:
                return Signal.STRONG_BUY
            else:
                return Signal.BUY

        elif action == 2:  # SELL
            if confidence >= 0.8:
                return Signal.STRONG_SELL
            else:
                return Signal.SELL

        return Signal.HOLD

    def _calculate_confidence(self, df: pd.DataFrame, action: int) -> float:
        """
        Calcule le niveau de confiance du signal basé sur les indicateurs techniques.

        Args:
            df: DataFrame avec les données et indicateurs
            action: Action prédite

        Returns:
            Score de confiance entre 0 et 1
        """
        confidence_factors = []

        # Récupérer les dernières valeurs
        last_row = df.iloc[-1]

        # RSI
        if 'rsi' in df.columns:
            rsi = last_row['rsi']
            if action == 1:  # BUY
                # RSI < 30 = oversold = bon pour acheter
                if rsi < 30:
                    confidence_factors.append(1.0)
                elif rsi < 50:
                    confidence_factors.append(0.7)
                else:
                    confidence_factors.append(0.3)
            elif action == 2:  # SELL
                # RSI > 70 = overbought = bon pour vendre
                if rsi > 70:
                    confidence_factors.append(1.0)
                elif rsi > 50:
                    confidence_factors.append(0.7)
                else:
                    confidence_factors.append(0.3)

        # MACD
        if 'macd' in df.columns and 'macd_signal' in df.columns:
            macd = last_row['macd']
            macd_signal = last_row['macd_signal']
            macd_diff = macd - macd_signal

            if action == 1 and macd_diff > 0:  # BUY et MACD positif
                confidence_factors.append(0.8)
            elif action == 2 and macd_diff < 0:  # SELL et MACD négatif
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.5)

        # Bollinger Bands
        if 'bb_high' in df.columns and 'bb_low' in df.columns:
            price = last_row['close']
            bb_high = last_row['bb_high']
            bb_low = last_row['bb_low']

            if action == 1 and price < bb_low:  # BUY près de la bande basse
                confidence_factors.append(0.9)
            elif action == 2 and price > bb_high:  # SELL près de la bande haute
                confidence_factors.append(0.9)
            else:
                confidence_factors.append(0.5)

        # Volume
        if 'volume_ratio' in df.columns:
            volume_ratio = last_row['volume_ratio']
            if volume_ratio > 1.5:  # Volume élevé = plus de confiance
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.5)

        # Calculer la confiance moyenne
        if confidence_factors:
            confidence = np.mean(confidence_factors)
        else:
            confidence = 0.5

        return confidence

    def _get_key_indicators(self, df: pd.DataFrame) -> Dict:
        """
        Récupère les indicateurs clés du dernier point.

        Args:
            df: DataFrame avec les données

        Returns:
            Dict avec les indicateurs
        """
        last_row = df.iloc[-1]

        indicators = {
            'price': last_row['close'],
        }

        # Ajouter les indicateurs disponibles
        indicator_cols = ['rsi', 'macd', 'macd_signal', 'bb_high', 'bb_low',
                         'sma_20', 'sma_50', 'volume_ratio', 'atr']

        for col in indicator_cols:
            if col in df.columns:
                indicators[col] = last_row[col]

        return indicators

    def stream_signals(self, interval_seconds: int = 60):
        """
        Stream les signaux en continu.

        Args:
            interval_seconds: Intervalle entre chaque génération de signal
        """
        print(f"Starting signal streaming for {self.symbol} ({self.timeframe})")
        print(f"Generating signal every {interval_seconds} seconds")
        print("Press Ctrl+C to stop\n")

        try:
            while True:
                signal_data = self.generate_signal()

                # Afficher le signal
                self._print_signal(signal_data)

                # Attendre
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            print("\nSignal streaming stopped.")

    def _print_signal(self, signal_data: Dict):
        """Affiche un signal de manière formatée."""
        signal = signal_data['signal']
        confidence = signal_data['confidence']
        price = signal_data['price']
        timestamp = signal_data['timestamp']

        # Couleurs (basique pour terminal)
        colors = {
            Signal.STRONG_BUY: '🟢',
            Signal.BUY: '🟩',
            Signal.HOLD: '⚪',
            Signal.SELL: '🟥',
            Signal.STRONG_SELL: '🔴'
        }

        symbol_emoji = colors.get(signal, '⚪')

        print("=" * 60)
        print(f"{symbol_emoji} {signal.value} {symbol_emoji}")
        print("=" * 60)
        print(f"Time:       {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Symbol:     {self.symbol}")
        print(f"Price:      ${price:.2f}")
        print(f"Confidence: {confidence * 100:.1f}%")

        # Afficher quelques indicateurs clés
        indicators = signal_data.get('indicators', {})
        if 'rsi' in indicators:
            print(f"RSI:        {indicators['rsi']:.2f}")
        if 'macd' in indicators:
            print(f"MACD:       {indicators['macd']:.2f}")

        print("=" * 60 + "\n")

    def get_signal_summary(self, last_n: int = 10) -> Dict:
        """
        Résumé des N derniers signaux.

        Args:
            last_n: Nombre de signaux à analyser

        Returns:
            Dict avec le résumé
        """
        if not self.signal_history:
            return {'error': 'No signals generated yet'}

        recent_signals = self.signal_history[-last_n:]

        signal_counts = {}
        for s in recent_signals:
            signal = s['signal']
            signal_counts[signal.value] = signal_counts.get(signal.value, 0) + 1

        avg_confidence = np.mean([s['confidence'] for s in recent_signals])

        return {
            'total_signals': len(recent_signals),
            'signal_distribution': signal_counts,
            'avg_confidence': avg_confidence,
            'last_signal': self.last_signal.value if self.last_signal else None,
            'last_signal_time': self.last_signal_time
        }
