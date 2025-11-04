#!/bin/bash
# Script de déploiement vers AWS EC2
# Usage: ./deploy_to_aws.sh <IP_AWS>

set -e

if [ -z "$1" ]; then
    echo "Usage: ./deploy_to_aws.sh <IP_AWS>"
    echo "Exemple: ./deploy_to_aws.sh ec2-3-123-45-67.compute.amazonaws.com"
    exit 1
fi

AWS_IP=$1
AWS_USER="ubuntu"  # ou ec2-user selon l'AMI
PROJECT_DIR="crypto-rl-trader"

echo "=== DÉPLOIEMENT VERS AWS EC2 ==="
echo "IP: $AWS_IP"
echo ""

# 1. Vérifier connexion SSH
echo "1. Test connexion SSH..."
ssh -o ConnectTimeout=5 $AWS_USER@$AWS_IP "echo 'Connexion OK'" || {
    echo "❌ Impossible de se connecter à $AWS_IP"
    echo "Vérifiez:"
    echo "  - L'IP est correcte"
    echo "  - Le Security Group autorise SSH (port 22)"
    echo "  - Votre clé SSH est correcte: ssh -i ~/.ssh/your-key.pem $AWS_USER@$AWS_IP"
    exit 1
}

# 2. Copier le projet
echo ""
echo "2. Copie des fichiers vers AWS..."
rsync -avz --progress \
    --exclude 'venv/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.git/' \
    --exclude 'models/' \
    --exclude '*.log' \
    ./ $AWS_USER@$AWS_IP:~/$PROJECT_DIR/

# 3. Setup distant
echo ""
echo "3. Setup environnement sur AWS..."
ssh $AWS_USER@$AWS_IP "cd ~/$PROJECT_DIR && chmod +x aws_setup.sh && ./aws_setup.sh"

# 4. Afficher instructions
echo ""
echo "✅ DÉPLOIEMENT TERMINÉ!"
echo ""
echo "📋 PROCHAINES ÉTAPES:"
echo "1. Connectez-vous: ssh $AWS_USER@$AWS_IP"
echo "2. Allez dans le projet: cd $PROJECT_DIR"
echo "3. Lancez l'optimisation:"
echo "   nohup python3 optimize_hyperparameters_v4.py --trials 100 > optim.log 2>&1 &"
echo "4. Suivez les logs: tail -f optim.log"
echo "5. Récupérez les résultats:"
echo "   scp -r $AWS_USER@$AWS_IP:~/$PROJECT_DIR/optimization_results/ ./"
echo ""
