"""
EnsembleAgent Multi-Marchés
Combine 3 agents spécialisés (Bull/Bear/Range) pour robustesse maximale
"""

import numpy as np
from typing import List, Tuple, Dict
import gymnasium as gym


class EnsembleAgentMultiMarket:
    """
    Ensemble d'agents spécialisés pour différents types de marchés.

    Stratégie:
    - Agent Bull: Maximise profits en marché haussier
    - Agent Bear: Limite pertes en marché baissier
    - Agent Range: Trade oscillations en marché latéral

    Méthode de vote: Majorité pondérée par confiance
    """

    def __init__(
        self,
        agent_bull,
        agent_bear,
        agent_range,
        voting_method: str = 'majority'  # 'majority' ou 'weighted'
    ):
        """
        Args:
            agent_bull: Agent spécialisé Bull Market
            agent_bear: Agent spécialisé Bear Market
            agent_range: Agent spécialisé Range Market
            voting_method: Méthode de vote ('majority' ou 'weighted')
        """
        self.agent_bull = agent_bull
        self.agent_bear = agent_bear
        self.agent_range = agent_range
        self.voting_method = voting_method

        self.agents = [agent_bull, agent_bear, agent_range]
        self.agent_names = ['BULL', 'BEAR', 'RANGE']

        # Poids pour vote pondéré (basé sur performance attendue)
        self.weights = {
            'BULL': 1.0,
            'BEAR': 1.0,
            'RANGE': 1.0
        }

        self.prediction_history = []

    def detect_market_regime(self, obs: np.ndarray) -> str:
        """
        Détecte le régime de marché actuel (simple heuristique).

        Dans une version avancée, utiliser un classifier ML.
        Pour l'instant, on utilise le vote majoritaire des agents.

        Args:
            obs: Observation actuelle

        Returns:
            'BULL', 'BEAR', ou 'RANGE'
        """
        # Version simple: retourner 'UNKNOWN' et laisser le vote décider
        # Dans Phase 4, on ajoutera un vrai détecteur de régime
        return 'UNKNOWN'

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = True
    ) -> Tuple[int, Dict]:
        """
        Prédit l'action en combinant les prédictions des 3 agents.

        Args:
            obs: Observation actuelle
            deterministic: Mode déterministe

        Returns:
            action: Action choisie (0=HOLD, 1=BUY, 2=SELL)
            info: Informations sur le vote
        """
        # Obtenir prédictions de chaque agent
        predictions = []
        for agent, name in zip(self.agents, self.agent_names):
            action, _ = agent.predict(obs, deterministic=deterministic)
            # Convertir en int si nécessaire
            action_int = int(action) if isinstance(action, np.ndarray) else action
            predictions.append({
                'agent': name,
                'action': action_int,
                'weight': self.weights[name]
            })

        # Vote
        if self.voting_method == 'majority':
            final_action = self._majority_vote(predictions)
        else:  # weighted
            final_action = self._weighted_vote(predictions)

        # Info
        info = {
            'predictions': predictions,
            'final_action': final_action,
            'voting_method': self.voting_method
        }

        self.prediction_history.append(info)

        return final_action, info

    def _majority_vote(self, predictions: List[Dict]) -> int:
        """Vote à la majorité simple."""
        actions = [p['action'] for p in predictions]

        # Compter les votes
        votes = {0: 0, 1: 0, 2: 0}
        for action in actions:
            votes[action] += 1

        # Retourner l'action avec le plus de votes
        max_votes = max(votes.values())

        # En cas d'égalité, choisir HOLD par sécurité
        if list(votes.values()).count(max_votes) > 1:
            return 0  # HOLD

        return max(votes, key=votes.get)

    def _weighted_vote(self, predictions: List[Dict]) -> int:
        """Vote pondéré par les poids des agents."""
        votes = {0: 0.0, 1: 0.0, 2: 0.0}

        for pred in predictions:
            votes[pred['action']] += pred['weight']

        return max(votes, key=votes.get)

    def update_weights(self, performances: Dict[str, float]):
        """
        Met à jour les poids basés sur les performances observées.

        Args:
            performances: Dict {'BULL': sharpe_ratio, 'BEAR': ..., 'RANGE': ...}
        """
        # Normaliser les performances pour obtenir des poids
        total_perf = sum(max(0, p) for p in performances.values())

        if total_perf > 0:
            for agent_name in self.agent_names:
                self.weights[agent_name] = max(0, performances.get(agent_name, 0)) / total_perf

        # S'assurer qu'au moins un poids est > 0
        if sum(self.weights.values()) == 0:
            for agent_name in self.agent_names:
                self.weights[agent_name] = 1.0 / len(self.agent_names)

    def get_vote_statistics(self) -> Dict:
        """Retourne des statistiques sur les votes."""
        if not self.prediction_history:
            return {}

        agent_agreements = {name: 0 for name in self.agent_names}
        total_predictions = len(self.prediction_history)

        for pred_info in self.prediction_history:
            for pred in pred_info['predictions']:
                if pred['action'] == pred_info['final_action']:
                    agent_agreements[pred['agent']] += 1

        # Calculer pourcentages
        agreement_pct = {
            agent: (count / total_predictions * 100) if total_predictions > 0 else 0
            for agent, count in agent_agreements.items()
        }

        return {
            'total_predictions': total_predictions,
            'agent_agreements': agent_agreements,
            'agreement_percentages': agreement_pct,
            'current_weights': self.weights.copy()
        }
