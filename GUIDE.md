# Guide d'utilisation - Crypto RL Trader

Guide complet pour utiliser le système de trading basé sur le Reinforcement Learning.

## Table des matières

1. [Installation](#installation)
2. [Workflow complet](#workflow-complet)
3. [Entraînement des agents](#entraînement-des-agents)
4. [Optimisation des hyperparamètres](#optimisation-des-hyperparamètres)
5. [Backtesting](#backtesting)
6. [Génération de signaux](#génération-de-signaux)
7. [Conseils et bonnes pratiques](#conseils-et-bonnes-pratiques)

---

## Installation

### Prérequis
- Python 3.8+
- pip

### Étapes

```bash
# 1. Cloner ou naviguer vers le projet
cd crypto-rl-trader

# 2. Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

### Configuration (optionnel)

Créez un fichier `.env` si vous souhaitez utiliser des clés API d'exchange:

```bash
EXCHANGE_API_KEY=your_api_key
EXCHANGE_SECRET=your_secret_key
```

---

## Workflow complet

Voici le workflow complet pour obtenir des signaux de trading optimisés:

```
1. Collecter des données historiques
   ↓
2. Optimiser les hyperparamètres (optionnel mais recommandé)
   ↓
3. Entraîner plusieurs agents avec les meilleurs paramètres
   ↓
4. Backtester les agents sur données de test
   ↓
5. Sélectionner le(s) meilleur(s) agent(s)
   ↓
6. Générer des signaux en temps réel
```

---

## Entraînement des agents

### Entraînement basique

```bash
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 100000
```

### Options avancées

```bash
python train.py \
  --symbol ETH/USDT \
  --algorithm A2C \
  --timeframe 4h \
  --timesteps 200000 \
  --balance 50000 \
  --save-path models/my_best_model
```

#### Paramètres disponibles:

- `--symbol`: Paire de trading (ex: BTC/USDT, ETH/USDT)
- `--algorithm`: Algorithme RL (PPO, A2C, DQN, SAC)
- `--timeframe`: Période des bougies (1m, 5m, 15m, 1h, 4h, 1d)
- `--timesteps`: Nombre de pas d'entraînement
- `--balance`: Capital initial pour la simulation
- `--save-path`: Chemin pour sauvegarder le modèle

### Entraîner plusieurs agents

Pour améliorer la robustesse, entraînez plusieurs agents:

```bash
# Agent 1 - PPO
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 100000 --save-path models/btc_ppo_1

# Agent 2 - A2C
python train.py --symbol BTC/USDT --algorithm A2C --timesteps 100000 --save-path models/btc_a2c_1

# Agent 3 - PPO avec plus de timesteps
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 200000 --save-path models/btc_ppo_2
```

---

## Optimisation des hyperparamètres

L'optimisation des hyperparamètres améliore considérablement les performances.

### Optimisation basique

```bash
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 50
```

### Optimisation avancée

```bash
python optimize.py \
  --symbol BTC/USDT \
  --algorithm PPO \
  --n-trials 100 \
  --timesteps 50000 \
  --timeframe 1h \
  --db-path data/params.db
```

#### Paramètres:

- `--n-trials`: Nombre d'essais d'optimisation (plus = meilleur mais plus long)
- `--timesteps`: Nombre de pas par essai
- `--db-path`: Chemin de la base de données SQLite pour stocker les résultats

### Utiliser les meilleurs paramètres

Après l'optimisation, les meilleurs paramètres sont sauvegardés dans:
- `config/best_params_{algorithm}_{symbol}.txt`
- Base de données: `data/params.db`

Vous pouvez consulter ces paramètres et les utiliser pour l'entraînement.

---

## Backtesting

Le backtesting permet d'évaluer les performances d'un agent sur des données historiques.

### Backtest basique

```bash
python backtest.py --model models/PPO_BTC_USDT_20240131_143022.zip --symbol BTC/USDT
```

### Options avancées

```bash
python backtest.py \
  --model models/my_best_model.zip \
  --symbol BTC/USDT \
  --algorithm PPO \
  --timeframe 1h \
  --balance 10000
```

### Métriques affichées

Le backtest affiche:
- **Total Return**: Rendement total (%)
- **Sharpe Ratio**: Ratio de Sharpe (risque-ajusté)
- **Sortino Ratio**: Ratio de Sortino (variante du Sharpe)
- **Max Drawdown**: Perte maximale (%)
- **Calmar Ratio**: Return / Max Drawdown
- **Win Rate**: Taux de trades gagnants (%)
- **Nombre de trades**: Total, Buy, Sell
- **Comparaison avec Buy & Hold**: Alpha généré

### Visualisations

Le backtest génère automatiquement des graphiques:
- Courbe d'équité (equity curve)
- Drawdown
- Distribution des actions

Les graphiques sont sauvegardés dans: `results/backtest_{symbol}_{timestamp}.png`

---

## Génération de signaux

C'est la partie la plus importante: obtenir des signaux de trading en temps réel.

### Signal unique (one-shot)

Génère un seul signal:

```bash
python generate_signals.py --model models/best_model.zip --symbol BTC/USDT
```

### Streaming en temps réel

Pour recevoir des signaux en continu:

```bash
python generate_signals.py \
  --model models/best_model.zip \
  --symbol BTC/USDT \
  --live \
  --interval 60
```

#### Paramètres:

- `--live`: Active le mode streaming
- `--interval`: Intervalle entre les signaux (en secondes)

### Utiliser un ensemble de modèles

Pour plus de robustesse, utilisez plusieurs modèles:

```bash
python generate_signals.py \
  --model models/model1.zip models/model2.zip models/model3.zip \
  --symbol BTC/USDT \
  --ensemble \
  --live \
  --interval 60
```

### Types de signaux

Le système génère 5 types de signaux:

- 🔴 **STRONG_SELL**: Signal de vente fort (confiance > 80%)
- 🟥 **SELL**: Signal de vente (confiance > 50%)
- ⚪ **HOLD**: Ne rien faire
- 🟩 **BUY**: Signal d'achat (confiance > 50%)
- 🟢 **STRONG_BUY**: Signal d'achat fort (confiance > 80%)

### Informations fournies

Chaque signal inclut:
- Type de signal
- Niveau de confiance (%)
- Prix actuel
- Timestamp
- Indicateurs techniques clés (RSI, MACD, etc.)

---

## Conseils et bonnes pratiques

### 1. Qualité des données

- Utilisez des données sur au moins 60-90 jours
- Plus de données = meilleur apprentissage
- Vérifiez la qualité des données (pas de gaps)

### 2. Choix de l'algorithme

**PPO (Proximal Policy Optimization)**
- ✅ Meilleur choix par défaut
- ✅ Stable et performant
- ✅ Fonctionne bien pour le trading

**A2C (Advantage Actor-Critic)**
- ✅ Plus rapide que PPO
- ⚠️ Peut être moins stable
- ✅ Bon pour itérations rapides

**DQN (Deep Q-Network)**
- ⚠️ Requiert plus de données
- ⚠️ Moins recommandé pour actions continues

**SAC (Soft Actor-Critic)**
- ✅ Très performant
- ⚠️ Plus complexe
- ✅ Bon pour exploration

### 3. Timeframes

- **1h**: Bon compromis (recommandé pour débuter)
- **4h**: Moins de bruit, signaux plus fiables
- **1d**: Stratégies long terme
- **15m/5m**: Plus de signaux mais plus de bruit

### 4. Optimisation

- Faites toujours une optimisation avant l'entraînement final
- Minimum 50 trials, idéal 100-200
- Sauvegardez les résultats dans la base de données

### 5. Ensemble de modèles

- Entraînez au moins 3-5 modèles différents
- Utilisez différents algorithmes ou paramètres
- L'ensemble améliore la robustesse

### 6. Backtesting

- Testez toujours avant de trader en réel
- Comparez avec Buy & Hold
- Objectif: Sharpe Ratio > 1.0
- Max Drawdown < 20%

### 7. Trading en réel

⚠️ **IMPORTANT**:

- Commencez avec de petits montants
- Ne tradez JAMAIS avec de l'argent que vous ne pouvez pas perdre
- Les performances passées ne garantissent pas les performances futures
- Utilisez toujours un stop-loss
- Diversifiez vos positions

### 8. Monitoring

- Surveillez régulièrement les performances
- Re-entraînez les modèles tous les mois
- Adaptez aux conditions de marché changeantes

---

## Exemples de workflows complets

### Workflow 1: Débutant (rapide)

```bash
# 1. Entraîner un agent simple
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 50000

# 2. Backtester
python backtest.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT

# 3. Générer un signal
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

### Workflow 2: Intermédiaire (optimisé)

```bash
# 1. Optimiser les hyperparamètres
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 50

# 2. Entraîner avec les meilleurs paramètres (manuellement ou via config)
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 150000

# 3. Backtester
python backtest.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT

# 4. Si résultats satisfaisants: stream des signaux
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT --live --interval 300
```

### Workflow 3: Avancé (production)

```bash
# 1. Optimiser pour plusieurs algorithmes
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 100
python optimize.py --symbol BTC/USDT --algorithm A2C --n-trials 100

# 2. Entraîner plusieurs agents avec meilleurs paramètres
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 200000 --save-path models/btc_ppo_best
python train.py --symbol BTC/USDT --algorithm A2C --timesteps 200000 --save-path models/btc_a2c_best
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 300000 --save-path models/btc_ppo_long

# 3. Backtester tous les modèles
python backtest.py --model models/btc_ppo_best.zip --symbol BTC/USDT
python backtest.py --model models/btc_a2c_best.zip --symbol BTC/USDT
python backtest.py --model models/btc_ppo_long.zip --symbol BTC/USDT

# 4. Utiliser un ensemble des meilleurs modèles
python generate_signals.py \
  --model models/btc_ppo_best.zip models/btc_a2c_best.zip models/btc_ppo_long.zip \
  --symbol BTC/USDT \
  --ensemble \
  --live \
  --interval 3600
```

---

## Support et améliorations

Ce système est inspiré du travail de @notadamking (RLTrader).

Pour améliorer le système, vous pouvez:

1. Ajouter plus d'indicateurs techniques
2. Implémenter des stratégies de risk management
3. Ajouter le support de plus d'exchanges
4. Implémenter des notifications (email, Telegram)
5. Créer une interface web

---

**Bon trading! 🚀**

⚠️ **Disclaimer**: Ce système est fourni à des fins éducatives. Trading comporte des risques. Ne tradez qu'avec de l'argent que vous pouvez vous permettre de perdre.
