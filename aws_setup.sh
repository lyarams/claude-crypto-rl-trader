#!/bin/bash
# Script de déploiement automatique sur AWS EC2
# Usage: ./aws_setup.sh

set -e

echo "=== SETUP AWS EC2 POUR RL TRADING ==="

# 1. Update système
echo "1. Mise à jour système..."
sudo apt-get update -y
sudo apt-get upgrade -y

# 2. Installation Python et dépendances
echo "2. Installation Python et pip..."
sudo apt-get install -y python3 python3-pip python3-venv git

# 3. Installation des packages Python
echo "3. Installation packages RL..."
pip3 install --upgrade pip
pip3 install stable-baselines3[extra] optuna pandas numpy gymnasium ta-lib

# 4. Installation de TA-Lib (pour les indicateurs techniques)
echo "4. Installation TA-Lib..."
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
cd ..
pip3 install TA-Lib

# 5. Configuration Git (optionnel)
echo "5. Configuration Git..."
git config --global user.name "AWS Trader"
git config --global user.email "trader@aws.local"

# 6. Créer structure de dossiers
echo "6. Création structure projet..."
mkdir -p ~/crypto-rl-trader
cd ~/crypto-rl-trader

echo ""
echo "✅ Setup terminé!"
echo "Prochaines étapes:"
echo "1. Copier les fichiers du projet: scp -r crypto-rl-trader/ ubuntu@<IP>:~/"
echo "2. Lancer optimisation: nohup python3 optimize_hyperparameters_v4.py --trials 100 &"
echo "3. Monitoring: tail -f nohup.out"
