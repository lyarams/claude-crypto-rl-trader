# Roadmap pour battre @notadamking (118% return, +10% alpha)

## Objectif Final
Créer un agent RL qui **surpasse les 118% de return et +10% d'alpha** de @notadamking, 
tout en étant **robuste dans tous les types de marchés**.

---

## Phase 1: Entraînement Multi-Conditions de Marché ⭐ CRITIQUE

### 1.1 Identifier et récupérer 3 types de périodes

**a) Marché HAUSSIER (Bull Market)**
- Critère: Return > +30% sur 4 mois
- Exemple: Oct 2020 - Fev 2021, ou toute période avec forte hausse
- Objectif: Apprendre à maximiser les profits en tendance haussière
- **Déjà fait**: 2024-08-27 → 2024-12-25 (+57.76%)

**b) Marché BAISSIER (Bear Market)**
- Critère: Return < -20% sur 4 mois  
- Exemple: Nov 2021 - Mai 2022, ou Juin 2022 - Nov 2022
- Objectif: Apprendre à limiter les pertes, vendre rapidement, éviter positions longues
- **À faire**: Récupérer données période baissière

**c) Marché LATÉRAL/RANGE (Sideways Market)**
- Critère: -10% < Return < +10% sur 4 mois
- Exemple: Périodes de consolidation
- Objectif: Apprendre à trader les oscillations, acheter bas/vendre haut
- **À faire**: Récupérer données période range

### 1.2 Stratégie d'entraînement multi-conditions

```python
# Entraîner 3 agents spécialisés
agent_bull = train_on_bull_market()    # Maximiser profits en hausse
agent_bear = train_on_bear_market()    # Minimiser pertes en baisse  
agent_range = train_on_range_market()  # Capturer oscillations

# Option A: Ensemble des 3 agents
ensemble_agent = EnsembleAgent([agent_bull, agent_bear, agent_range])

# Option B: Agent unique entraîné sur données mixtes
mixed_data = concat([bull_data, bear_data, range_data])
universal_agent = train_on_mixed_data(mixed_data)
```

### 1.3 Métriques de robustesse

L'agent doit performer sur CHAQUE type de marché:
- Bull Market: Alpha > +10%
- Bear Market: Max DD < -15% (limiter les pertes)
- Range Market: Win Rate > 60% (trader les oscillations)

---

## Phase 2: Optimisation des Hyperparamètres

### 2.1 Utiliser Optuna pour optimiser

```bash
python optimize.py \
  --symbol BTC/USDT \
  --algorithm PPO \
  --n-trials 200 \
  --timesteps 100000 \
  --data bull,bear,range  # Optimiser sur données mixtes
```

**Paramètres à optimiser:**
- learning_rate: [0.00001, 0.001]
- n_steps: [1024, 8192]
- batch_size: [32, 256]
- ent_coef: [0.0, 0.1] (CRUCIAL pour exploration SELL)
- gamma: [0.95, 0.999]
- max_position_duration: [20, 100]
- reward_bonus_sell: [0.05, 0.2]

### 2.2 Objectif d'optimisation

Maximiser le **Sortino Ratio moyen** sur les 3 types de marchés:
```
score = (sortino_bull + sortino_bear + sortino_range) / 3
```

---

## Phase 3: Architecture avancée

### 3.1 Ensemble de modèles

Entraîner 5-10 agents avec:
- Algorithmes différents (PPO, A2C, SAC)
- Seeds différents
- Hyperparamètres variés

```python
ensemble = EnsembleAgent([
    agent_ppo_1,
    agent_ppo_2, 
    agent_a2c_1,
    agent_sac_1,
    agent_ppo_optimized
])
```

**Méthode de vote:**
- Majorité simple
- Moyenne pondérée par Sharpe Ratio
- Vote avec confiance

### 3.2 Features Engineering

Ajouter plus d'indicateurs:
- Market regime detection (Bull/Bear/Range classifier)
- Volume profile
- Order flow (si disponible)
- Sentiment indicators
- Multi-timeframe (1h + 4h + 1d)

---

## Phase 4: Fonction de Récompense Optimale

### 4.1 Récompense adaptative selon le marché

```python
if market_regime == 'BULL':
    reward += 0.15 * profit_pct  # Forte récompense profits
elif market_regime == 'BEAR':
    reward += 0.20 * (-loss_limited_pct)  # Récompense limiter pertes
    reward += 0.10 if sell_quickly else -0.05
elif market_regime == 'RANGE':
    reward += 0.10 * swing_trade_profit  # Récompense swings courts
```

### 4.2 Pénalités intelligentes

- Pénalité pour HOLD trop long en marché baissier: -0.05
- Pénalité pour vendre trop tôt en marché haussier: -0.02
- Bonus pour vendre au pic local: +0.10

---

## Phase 5: Validation rigoureuse

### 5.1 Walk-Forward Analysis

```
Train: Mois 1-4 (bull)  → Test: Mois 5 (bull)
Train: Mois 1-4 (bear)  → Test: Mois 5 (bear)
Train: Mois 1-4 (range) → Test: Mois 5 (range)
Train: Mixed 12 mois    → Test: Mois 13-16 (tous types)
```

### 5.2 Backtesting complet

- Minimum 1 an de données out-of-sample
- Tester sur au moins 3 périodes de chaque type
- Calculer métriques pour CHAQUE période:
  - Return, Alpha, Sharpe, Sortino, Calmar
  - Max DD, Win Rate, Profit Factor
  - Trades par semaine, Hold time moyen

### 5.3 Monte Carlo Simulation

- Simuler 1000 scénarios de marché
- Vérifier robustesse dans 95% des cas
- Stress test: pire cas acceptable

---

## Phase 6: Production et monitoring

### 6.1 Déploiement

```bash
# Générer signaux live avec ensemble
python generate_signals.py \
  --model models/ensemble_bull.zip \
          models/ensemble_bear.zip \
          models/ensemble_range.zip \
  --ensemble \
  --symbol BTC/USDT \
  --live \
  --interval 3600
```

### 6.2 Monitoring en temps réel

- Tracking des métriques live
- Alerte si drawdown > -10%
- Re-training mensuel avec nouvelles données

### 6.3 Notifications (mobile)

```bash
# Intégration Telegram
python generate_signals.py \
  --telegram-bot-token YOUR_TOKEN \
  --telegram-chat-id YOUR_CHAT_ID
```

---

## Timeline estimé

| Phase | Durée | Tâches principales |
|-------|-------|-------------------|
| Phase 1 | 2-3 jours | Récupérer données bull/bear/range, entraîner 3 agents |
| Phase 2 | 1-2 jours | Optimisation Optuna (200 trials) |
| Phase 3 | 1 jour | Créer ensemble de 5-10 modèles |
| Phase 4 | 1 jour | Améliorer fonction de récompense |
| Phase 5 | 1-2 jours | Walk-forward, backtesting rigoureux |
| Phase 6 | 1 jour | Déploiement, notifications |
| **TOTAL** | **7-10 jours** | Pour battre @notadamking |

---

## Critères de succès

### Minimum (acceptable):
- ✓ Agent fait des SELL (win rate > 50%)
- ✓ Alpha > +5% sur au moins 2 types de marchés
- ✓ Max DD < -20% sur tous les marchés
- ✓ Sharpe Ratio > 1.5 global

### Objectif (battre @notadamking):
- ✓ Return > 120% sur période bull comparable
- ✓ Alpha > +10% vs Buy & Hold
- ✓ Robuste sur bull/bear/range
- ✓ Sharpe > 2.0, Sortino > 2.5

### Excellence (au-delà):
- ✓ Return > 150% sur période bull
- ✓ Alpha > +15%
- ✓ Profit Factor > 2.0
- ✓ Fonctionne sur multiple cryptos (BTC, ETH, BNB)

---

## Fichiers à créer

1. `scripts/fetch_market_periods.py` - Récupérer bull/bear/range data
2. `environment/trading_env_v3.py` - Récompense adaptative au régime
3. `agents/ensemble_agent_v2.py` - Ensemble amélioré
4. `training/multi_market_trainer.py` - Entraîner sur données mixtes
5. `notifications/telegram_bot.py` - Notifications mobile
6. `validation/walk_forward.py` - Walk-forward analysis
7. `optimization/optuna_multi_market.py` - Optimisation multi-marchés

---

## Commandes à exécuter

```bash
# Phase 1: Données multi-marchés
python scripts/fetch_market_periods.py --output data/market_periods/

# Phase 2: Entraînement agents spécialisés  
python train_multi_market.py --markets bull bear range --timesteps 200000

# Phase 3: Optimisation
python optimize_multi_market.py --n-trials 200

# Phase 4: Ensemble
python create_ensemble.py --models models/bull*.zip models/bear*.zip models/range*.zip

# Phase 5: Validation
python walk_forward_test.py --ensemble models/final_ensemble.zip

# Phase 6: Production
python generate_signals.py --model models/final_ensemble.zip --live --telegram
```

---

**Version**: 2.0
**Date**: 2025-11-01
**Objectif**: Battre @notadamking (118% return, +10% alpha) avec robustesse multi-marchés

