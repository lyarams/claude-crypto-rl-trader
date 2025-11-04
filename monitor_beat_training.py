"""
Script de surveillance de l'entraînement Beat Notadamking
Affiche la progression en temps réel
"""

import os
import time
import json

def check_training_status():
    """Vérifie le statut de l'entraînement."""

    print("="*100)
    print("SURVEILLANCE ENTRAÎNEMENT BEAT NOTADAMKING")
    print("="*100)
    print()

    # Check if models exist
    models_dir = 'models/beat_notadamking'

    if not os.path.exists(models_dir):
        print("⏳ Dossier models/beat_notadamking non créé - entraînement pas encore démarré")
        return False

    # Count trained models
    models = [f for f in os.listdir(models_dir) if f.endswith('.zip')]
    num_models = len(models)

    print(f"Agents entraînés: {num_models}/5")
    print()

    for model_file in sorted(models):
        agent_num = model_file.replace('agent_', '').replace('.zip', '')
        model_path = os.path.join(models_dir, model_file)
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        modified = time.ctime(os.path.getmtime(model_path))
        print(f"  ✅ Agent {agent_num}: {size_mb:.1f} MB (modifié: {modified})")

    print()

    # Check results file
    results_file = 'results/beat_notadamking_agents_performance.csv'

    if os.path.exists(results_file):
        print("✅ Fichier de résultats créé!")
        print(f"   {results_file}")

        # Read and display results
        import pandas as pd
        df = pd.read_csv(results_file)

        print()
        print("="*100)
        print("RÉSULTATS PRÉLIMINAIRES")
        print("="*100)
        print()

        avg_results = df[df['Market'] == 'AVERAGE'].sort_values('sortino', ascending=False)
        print(avg_results[['Agent', 'return_pct', 'alpha_pct', 'sortino', 'win_rate']].to_string(index=False))

        print()
        print("="*100)
        print("COMPARAISON VS @NOTADAMKING")
        print("="*100)
        print()

        best = avg_results.iloc[0]

        print(f"Meilleur Agent: {best['Agent']}")
        print(f"  Return: {best['return_pct']:+.2f}% (cible: >118%)")
        print(f"  Alpha: {best['alpha_pct']:+.2f}% (cible: >+10%)")
        print(f"  Sortino: {best['sortino']:.3f} (cible: >1.0)")
        print()

        objectives_met = sum([
            best['return_pct'] > 118.0,
            best['alpha_pct'] > 10.0,
            best['sortino'] > 1.0
        ])

        if objectives_met == 3:
            print("🎉 TOUS LES OBJECTIFS ATTEINTS! @NOTADAMKING BATTU!")
        elif objectives_met == 2:
            print("🎊 2/3 objectifs atteints - Très proche!")
        elif objectives_met == 1:
            print("⚠️  1/3 objectif atteint")
        else:
            print("❌ Aucun objectif atteint pour le moment")

        print()
        return True
    else:
        if num_models == 5:
            print("⏳ 5 agents entraînés, évaluation en cours...")
        elif num_models > 0:
            print(f"⏳ Entraînement en cours... ({num_models}/5 agents terminés)")
        else:
            print("⏳ Entraînement en cours... (aucun agent terminé)")

        return False

if __name__ == '__main__':
    complete = check_training_status()

    if complete:
        print()
        print("="*100)
        print("✅ ENTRAÎNEMENT TERMINÉ!")
        print("="*100)
    else:
        print()
        print("="*100)
        print("Entraînement en cours... Réexécutez ce script pour voir la progression.")
        print("="*100)
