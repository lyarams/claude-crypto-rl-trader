# 🚀 GUIDE DÉPLOIEMENT AWS EC2

Guide complet pour déployer l'optimisation RL sur AWS EC2.

## 📋 PRÉREQUIS

1. **Compte AWS** (gratuit pour commencer)
2. **Clé SSH** (~/.ssh/id_rsa ou créer une nouvelle)
3. **AWS CLI** (optionnel mais recommandé)

## 🎯 OPTION 1: DÉPLOIEMENT MANUEL (Console AWS)

### Étape 1: Créer une instance EC2

1. **Aller sur AWS Console** → EC2 → Launch Instance

2. **Configurer l'instance:**
   - **Name:** `rl-trader-optimizer`
   - **AMI:** Ubuntu Server 22.04 LTS (gratuit)
   - **Instance type:** c6i.4xlarge (16 vCPUs, 32GB RAM)
     - Pour test: t3.xlarge (4 vCPUs, 16GB RAM) - moins cher
   - **Key pair:** Créer une nouvelle clé ou utiliser existante
   - **Storage:** 50 GB gp3

3. **Security Group:**
   - Autoriser SSH (port 22) depuis votre IP
   ```
   Type: SSH
   Port: 22
   Source: My IP
   ```

4. **Advanced Details → Request Spot instances** ✅
   - Économisez 70% du coût!

5. **Launch Instance**

### Étape 2: Récupérer l'IP publique

```bash
# Dans la console EC2, noter l'IP publique
# Exemple: 3.123.45.67
```

### Étape 3: Déployer le projet

```bash
# Depuis votre Mac, dans VS Code terminal:
cd "/Users/langeronfrederick/Visual studio/crypto-rl-trader"

# Rendre les scripts exécutables
chmod +x aws_setup.sh deploy_to_aws.sh

# Déployer (remplacer par votre IP)
./deploy_to_aws.sh ubuntu@3.123.45.67
```

### Étape 4: Lancer l'optimisation

```bash
# Se connecter à l'instance
ssh ubuntu@3.123.45.67

# Aller dans le projet
cd crypto-rl-trader

# Lancer l'optimisation en background
nohup python3 optimize_hyperparameters_v4.py --trials 100 > optim.log 2>&1 &

# Suivre les logs en temps réel
tail -f optim.log
```

## ⚡ OPTION 2: DÉPLOIEMENT AUTOMATIQUE (AWS CLI)

```bash
# 1. Installer AWS CLI (une seule fois)
brew install awscli

# 2. Configurer AWS
aws configure
# Entrer: Access Key ID, Secret Access Key, Region (eu-west-1)

# 3. Lancer l'instance EC2 (spot)
aws ec2 run-instances \
    --image-id ami-0694d931cee176e7d \
    --instance-type c6i.4xlarge \
    --key-name your-key-name \
    --security-group-ids sg-xxxxx \
    --instance-market-options '{"MarketType":"spot"}' \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":50}}]' \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=rl-trader}]'

# 4. Récupérer l'IP
aws ec2 describe-instances --filters "Name=tag:Name,Values=rl-trader" \
    --query 'Reservations[*].Instances[*].PublicIpAddress' --output text

# 5. Déployer
./deploy_to_aws.sh ubuntu@<IP>
```

## 📊 MONITORING À DISTANCE

### Depuis votre Mac:

```bash
# Surveiller les logs
ssh ubuntu@<IP> "tail -f ~/crypto-rl-trader/optim.log"

# Vérifier l'avancement
ssh ubuntu@<IP> "tail -50 ~/crypto-rl-trader/optim.log | grep 'Trial\|Best'"

# Vérifier CPU usage
ssh ubuntu@<IP> "top -bn1 | head -20"
```

### Script de monitoring automatique:

```bash
# Créer un script local
cat > monitor_aws.sh << 'EOF'
#!/bin/bash
AWS_IP=$1
while true; do
    clear
    echo "=== MONITORING AWS @ $(date) ==="
    ssh ubuntu@$AWS_IP "tail -30 ~/crypto-rl-trader/optim.log | grep -E 'Trial|Best|Sortino'"
    sleep 60
done
EOF

chmod +x monitor_aws.sh
./monitor_aws.sh 3.123.45.67
```

## 💾 RÉCUPÉRATION DES RÉSULTATS

```bash
# Quand l'optimisation est finie
scp -r ubuntu@<IP>:~/crypto-rl-trader/optimization_results/ ./

# Vérifier les résultats
cat optimization_results/best_hyperparameters_v4_100k.json
```

## 🛑 ARRÊT ET NETTOYAGE

```bash
# Arrêter l'optimisation (si besoin)
ssh ubuntu@<IP> "pkill -f optimize_hyperparameters"

# Terminer l'instance EC2 (console AWS)
# ou avec AWS CLI:
aws ec2 terminate-instances --instance-ids i-xxxxx
```

## 💰 ESTIMATION DES COÛTS

### c6i.4xlarge (16 vCPUs):
- **On-Demand:** $0.68/heure
- **Spot:** $0.20/heure (-70%)
- **20h d'optimisation:** ~$4 (Spot)

### t3.xlarge (4 vCPUs) - Pour test:
- **On-Demand:** $0.17/heure
- **Spot:** $0.05/heure
- **20h d'optimisation:** ~$1 (Spot)

## 🎯 PARALLÉLISATION MASSIVE

Avec 16 vCPUs, lancer plusieurs optimisations:

```bash
# SSH vers l'instance
ssh ubuntu@<IP>
cd crypto-rl-trader

# Lancer 3 optimisations en parallèle
nohup python3 optimize_hyperparameters_v4.py --trials 50 --study-name v4_run1 > v4_1.log 2>&1 &
nohup python3 optimize_hyperparameters_v4.py --trials 50 --study-name v4_run2 > v4_2.log 2>&1 &
nohup python3 optimize_hyperparameters_v4.py --trials 50 --study-name v4_run3 > v4_3.log 2>&1 &

# Monitoring
tail -f v4_1.log v4_2.log v4_3.log
```

## 🔧 TROUBLESHOOTING

### Impossible de se connecter SSH:
```bash
# Vérifier Security Group autorise votre IP
# Vérifier clé SSH correcte:
ssh -i ~/.ssh/your-key.pem ubuntu@<IP>
```

### Installation échoue:
```bash
# Se connecter et vérifier logs
ssh ubuntu@<IP>
cat /var/log/cloud-init-output.log
```

### Optimisation trop lente:
```bash
# Utiliser instance plus puissante: c6i.8xlarge (32 vCPUs)
# ou paralléliser avec plusieurs instances
```

## 📝 RÉSUMÉ COMMANDES RAPIDES

```bash
# 1. Déployer
./deploy_to_aws.sh ubuntu@<IP>

# 2. Lancer optimisation
ssh ubuntu@<IP> "cd crypto-rl-trader && nohup python3 optimize_hyperparameters_v4.py --trials 100 > optim.log 2>&1 &"

# 3. Suivre
ssh ubuntu@<IP> "tail -f crypto-rl-trader/optim.log"

# 4. Récupérer résultats
scp -r ubuntu@<IP>:~/crypto-rl-trader/optimization_results/ ./

# 5. Terminer instance (console AWS)
```

## ✅ AVANTAGES AWS

- ✅ Tourne 24/7 sans veille
- ✅ 4x plus rapide (16 vCPUs vs 4)
- ✅ Pas de surchauffe Mac
- ✅ Coût: ~$4 pour 20h (Spot)
- ✅ Parallélisation facile
