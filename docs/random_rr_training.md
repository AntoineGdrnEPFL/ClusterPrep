# RR simulés aléatoires, nRR réels et test exclusivement réel

Les cinq fichiers `configs/simulated_rr/random_dual_radio/fold_0.json` à `fold_4.json` utilisent le même pipeline que la sélection visible. Ils remplacent le registre annoté par un tirage indépendant des annotations : 200 couples snapshot–amas parmi les HDF5 configurés, une projection aléatoire x/y/z par couple, sans remise et avec seed 42. Chaque projection est supposée positive RR, sans affirmation de visibilité vérifiée.

Le tirage est réalisé une seule fois de façon déterministe puis figé dans `results/random_rr_dual_radio/random_registry.json`. Les mêmes identifiants numériques d'amas sont regroupés entre snapshots ; les correspondances physiques restent non vérifiées. Les cinq plis sont des partitions des groupes : quatre blocs en train et un en validation. Les proportions de projections peuvent varier selon la taille des groupes. Aucun amas simulé n'entre dans le test.

Les splits réels historiques sont conservés : nRR réels en train/validation, test fixe de 58 amas réels RR et nRR. Les références instrumentales proviennent uniquement du train réel de chaque pli. Tous les modèles utilisent DualEncoderCNN avec le seul encodeur radio, 128×128, et le prétraitement partagé de l'étude ; S099 reste observé à z=0,1.

Depuis la racine du projet :

```sh
# Vérifier les cinq sélections et splits, sans générer d'images ni entraîner :
./train_random_rr_5folds.sh --prepare-only

# Générer les simulations et entraîner les cinq plis successivement :
./train_random_rr_5folds.sh

# Ou un seul pli :
./train_visible_rr.sh --config clusterprep/configs/simulated_rr/random_dual_radio/fold_0.json

# Après sélection du modèle sur la validation, évaluation réelle seule :
./train_visible_rr.sh --evaluate-real results/random_rr_dual_radio/A/fold_0/training/NOM_DU_RUN
```

Le nom historique `train_visible_rr.sh` désigne le lanceur partagé et n'impose pas de sélection visible : c'est la configuration qui choisit la stratégie. Aucun test n'est évalué pendant l'entraînement par défaut. Les résultats de cette stratégie sont séparés des entraînements annotés.

Les champs `random_selection.halo_count`, `projections_per_halo`, `seed` et `n_folds` contrôlent le tirage. Ils doivent rester identiques dans les cinq configurations. Pour changer de sélection, choisir également un nouveau `output_dir` commun : le registre existant refuse les modifications silencieuses. Les amas retenus et toutes leurs projections/augmentations restent dans leur partition.
