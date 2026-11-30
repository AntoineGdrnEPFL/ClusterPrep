# DualEncoderCNN radio : RR simulés visibles et amas réels

Les cinq configurations sont dans `configs/simulated_rr/visible_dual_radio/fold_0.json` à `fold_4.json`. Depuis la racine du projet :

```sh
./train_visible_rr.sh --config clusterprep/configs/simulated_rr/visible_dual_radio/fold_0.json --prepare-only
./train_visible_rr.sh --config clusterprep/configs/simulated_rr/visible_dual_radio/fold_0.json
```

La première commande vérifie les sources et fige les splits mixtes. La seconde génère (ou réutilise) les FITS simulés du pli, puis lance l'entraînement. `--generate-only` s'arrête après la génération. Les chemins des configurations sont résolus relativement au fichier JSON.

Pour lancer successivement les cinq entraînements :

```sh
for fold in 0 1 2 3 4; do
  ./train_visible_rr.sh --config "clusterprep/configs/simulated_rr/visible_dual_radio/fold_${fold}.json"
done
```

## Données et séparation

Le registre figé des projections visibles fournit les positifs simulés et leurs groupes train/validation/test. Les splits réels historiques sont réutilisés : non-RR réels en développement, RR réels réservés au test. Les autres projections HDF5 ne sont jamais ajoutées. Chaque simulation est labellisée RR et toutes les projections du même groupe restent dans la même partition.

| Pli | Train réel / simulé | Validation réelle / simulée | Test réel / simulé |
| --- | --- | --- | --- |
| 0 | 119 / 141 | 30 / 32 | 58 / 42 |
| 1 | 119 / 139 | 30 / 34 | 58 / 42 |
| 2 | 119 / 142 | 30 / 31 | 58 / 42 |
| 3 | 119 / 138 | 30 / 35 | 58 / 42 |
| 4 | 120 / 132 | 29 / 41 | 58 / 42 |

Le test est fixe en identifiants entre plis. Les observations simulées sont générées par pli, avec des références instrumentales exclusivement issues de son train réel. Le bruit et l'observation peuvent donc différer entre plis. Les nouveaux bruits ne constituent pas de nouvelles annotations manuelles : le label visible est hérité de la projection sélectionnée.

## Réutilisation du pipeline

`train_visible_rr` assemble les splits et adapte le manifeste ; `generate_simulated_rr.generate` réalise les observations avec `load_projection`, `observe` et le bruit empirique existants. `ClusterDataset`, `ExperimentConfig`, `build_model` et `run_experiment` assurent le chargement et l'entraînement. La voie historique de génération reste inchangée lorsque le nouveau paramètre optionnel `split_bundle` est absent.

Le générateur produit une réalisation par projection, avec tau=0,3 et eta=1, sans amplification adaptative. S099 est observé à z=0,1. Les FITS flottants sont des images physiques, pas les aperçus PNG de revue. Réels et simulations utilisent la réduction du champ complet à 128×128 et la normalisation `noise_referenced` de l'étude. Aucun bruit supplémentaire n'est ajouté par le dataset.

`model: dual_encoder_cnn`, `mode: raw`, `modalities: [radio]` construit seulement l'encodeur radio et la tête de classification. Aucun encodeur X-ray, LEGACY ou Planck n'est créé. Les configs utilisent MPS, 200 epochs maximum, batch 16, learning rate 5e-5, early stopping sur `val_loss` avec patience 50. Modifier `device` pour CPU/CUDA selon la machine.

## Résultats et test

Les sorties sont sous `results/visible_rr_dual_radio/A/fold_N/` : splits mixtes figés, génération, FITS, manifeste et dossier `training/` du trainer existant. Les empreintes et l'appartenance des groupes/références sont vérifiées avant chargement. Une relance réutilise les FITS conformes ; elle ne garantit pas la reprise d'un entraînement interrompu, qui suit les règles du trainer existant.

Par défaut, aucun score test n'est calculé. `--evaluate-test` autorise explicitement l'évaluation en fin d'entraînement ; ne pas utiliser ce score pour choisir le pli ou les hyperparamètres. Les métriques par domaine (`validation_domain_metrics.json`, éventuellement `test_domain_metrics.json`) agrègent les probabilités par groupe et utilisent un seuil fixe de 0,5. Elles distinguent les observations réelles des simulations : la performance globale d'un test mélangé ne mesure pas seule la généralisation aux RR réels. Les rapports standard du trainer restent également disponibles.

## Tester uniquement les données réelles après l'entraînement

Choisir le run à évaluer à partir de la validation, puis recharger son checkpoint :

```sh
./train_visible_rr.sh --evaluate-real results/visible_rr_dual_radio/A/fold_0/training/NOM_DU_RUN
```

Remplacer `NOM_DU_RUN` par le nom du dossier créé par le trainer, contenant `best.pt`, `config.json` et `splits.json`. Cette commande ne demande pas `--config` : elle utilise les paramètres et les splits figés dans le run. Elle ne lance ni entraînement ni génération et exclut toutes les simulations du test. L'inférence est exécutée sur CPU, sans augmentation, avec un seuil fixe de 0,5 et le prétraitement radio de l'étude. Les empreintes des FITS réels sont vérifiées avant lecture.

Le rapport `real_test_evaluation.json` est écrit dans ce même dossier : probabilités individuelles, métriques agrégées par amas, matrice de confusion, précision, rappel, F1, ROC-AUC et PR-AUC. Le checkpoint reste inchangé. Le test réel est partagé entre plis : choisir un modèle sur la validation avant cette évaluation, sans choisir le meilleur modèle en fonction du score test.
