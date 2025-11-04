"""
Script d'auto-chaînage: surveille l'entraînement Beat et lance automatiquement l'ensemble
Comme demandé: "quand tu as fini ce qui est en cours enchaine sur les prochaines etapes"
"""

import os
import time
import subprocess
import sys


def check_training_complete():
    """Vérifie si l'entraînement Beat est terminé."""

    # Check if results file exists
    results_file = 'results/beat_notadamking_agents_performance.csv'

    if os.path.exists(results_file):
        # Check file is not empty and recent
        size = os.path.getsize(results_file)
        if size > 100:  # File has content
            print(f"✅ Entraînement Beat Notadamking TERMINÉ!")
            print(f"   {results_file} ({size} bytes)")
            return True

    # Check models
    models_dir = 'models/beat_notadamking'
    if os.path.exists(models_dir):
        models = [f for f in os.listdir(models_dir) if f.endswith('.zip')]
        num_models = len(models)

        if num_models == 5:
            print(f"⏳ 5 agents entraînés, évaluation en cours...")
        elif num_models > 0:
            print(f"⏳ Entraînement en cours... ({num_models}/5 agents terminés)")
        else:
            print(f"⏳ Entraînement en cours... (aucun agent terminé)")
    else:
        print(f"⏳ Entraînement pas encore démarré...")

    return False


def run_ensemble_creation():
    """Lance la création de l'ensemble."""
    print("\n" + "="*100)
    print("LANCEMENT AUTOMATIQUE: CRÉATION ENSEMBLE BEAT NOTADAMKING")
    print("="*100)
    print()

    result = subprocess.run(
        ['python3', 'create_beat_ensemble.py'],
        capture_output=False,
        text=True
    )

    if result.returncode == 0:
        print("\n✅ Ensemble créé avec succès!")
        return True
    else:
        print("\n❌ Erreur lors de la création de l'ensemble")
        return False


def main():
    """Surveillance automatique et chaînage."""

    print("="*100)
    print("AUTO-CHAÎNAGE BEAT NOTADAMKING")
    print("="*100)
    print("Surveille l'entraînement et lance automatiquement l'ensemble quand c'est terminé")
    print()

    max_wait = 120  # Maximum 2 heures
    check_interval = 60  # Check every 60 seconds
    elapsed = 0

    while elapsed < max_wait * 60:
        print(f"\n[{time.strftime('%H:%M:%S')}] Vérification du statut...")

        if check_training_complete():
            # Training complete, create ensemble
            success = run_ensemble_creation()

            if success:
                print("\n" + "="*100)
                print("🎉 CHAÎNAGE AUTOMATIQUE TERMINÉ AVEC SUCCÈS!")
                print("="*100)
                print()
                print("Prochaines étapes:")
                print("  1. Vérifiez results/final_beat_ensemble_results.json")
                print("  2. Comparez avec @notadamking (118% return, +10% alpha)")
                print()
                return 0
            else:
                print("\n⚠️  Chaînage interrompu (erreur)")
                return 1

        # Wait before next check
        print(f"Attente de {check_interval} secondes avant prochaine vérification...")
        time.sleep(check_interval)
        elapsed += check_interval

    print("\n⏰ Timeout atteint (2 heures)")
    print("L'entraînement n'est pas terminé. Relancez ce script plus tard.")
    return 2


if __name__ == '__main__':
    sys.exit(main())
