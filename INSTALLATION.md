# Guide d'Installation - Crypto RL Trader

## Prérequis

- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)
- Connexion internet (pour télécharger les données)

## Installation Étape par Étape

### 1. Naviguer vers le projet

```bash
cd crypto-rl-trader
```

### 2. Créer un environnement virtuel (recommandé)

**Sur macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Sur Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

Cette commande installe tous les packages nécessaires:
- numpy, pandas (manipulation de données)
- gymnasium (environnement RL)
- stable-baselines3 (algorithmes RL)
- torch (deep learning)
- ccxt (données de marché)
- ta, pandas-ta (indicateurs techniques)
- optuna (optimisation)
- matplotlib, plotly (visualisation)
- Et plus...

### 4. Vérifier l'installation

```bash
python example_workflow.py
```

Choisissez l'option 1 (Démo rapide) pour vérifier que tout fonctionne.

## Installation avec GPU (optionnel)

Pour accélérer l'entraînement avec un GPU NVIDIA:

### 1. Installer CUDA Toolkit

Visitez: https://developer.nvidia.com/cuda-downloads

### 2. Installer PyTorch avec support GPU

```bash
# Désinstaller torch CPU
pip uninstall torch

# Installer torch GPU
# Pour CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Pour CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Vérifier GPU

```python
import torch
print(torch.cuda.is_available())  # Devrait afficher True
```

## Problèmes Courants

### Erreur: "No module named 'gymnasium'"

```bash
pip install gymnasium
```

### Erreur: "No module named 'stable_baselines3'"

```bash
pip install stable-baselines3
```

### Erreur: "ccxt" connection issues

- Vérifiez votre connexion internet
- Certains pays peuvent bloquer l'accès aux exchanges
- Essayez d'utiliser un VPN si nécessaire

### Erreur: Version de Python trop ancienne

```bash
# Vérifier la version
python --version

# Si < 3.8, installez Python 3.8+
# macOS:
brew install python@3.10

# Ubuntu/Debian:
sudo apt-get install python3.10

# Windows: Téléchargez depuis python.org
```

## Configuration Optionnelle

### Variables d'environnement

Créez un fichier `.env` dans le dossier du projet:

```env
# Clés API (optionnel, uniquement pour trading réel)
EXCHANGE_API_KEY=your_api_key_here
EXCHANGE_SECRET=your_secret_key_here

# Configuration (optionnel)
DEFAULT_SYMBOL=BTC/USDT
DEFAULT_TIMEFRAME=1h
```

### Configuration personnalisée

Éditez `config/default_config.yaml` pour personnaliser:
- Exchange par défaut
- Symboles
- Paramètres d'entraînement
- Etc.

## Mise à Jour

Pour mettre à jour les dépendances:

```bash
pip install -r requirements.txt --upgrade
```

## Désinstallation

Pour supprimer l'environnement virtuel:

```bash
# Désactiver l'environnement
deactivate

# Supprimer le dossier
rm -rf venv/
```

## Support

Si vous rencontrez des problèmes:

1. Vérifiez que Python 3.8+ est installé
2. Vérifiez que toutes les dépendances sont installées
3. Essayez de réinstaller dans un nouvel environnement virtuel
4. Consultez la documentation:
   - [QUICKSTART.md](QUICKSTART.md)
   - [GUIDE.md](GUIDE.md)

## Prochaines Étapes

Une fois installé:

1. Lisez [QUICKSTART.md](QUICKSTART.md) pour commencer rapidement
2. Exécutez `python example_workflow.py` pour la démo
3. Consultez [GUIDE.md](GUIDE.md) pour le guide complet

---

Installation réussie? Passez au [QUICKSTART.md](QUICKSTART.md)! 🚀
