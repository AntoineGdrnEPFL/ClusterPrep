# Stratégie hybride : RR réels + simulés, nRR réels

Cette stratégie utilise les RR réels, les RR simulés et les nRR réels en **train et validation**. Le **test est exclusivement réel**, avec des RR et des nRR. Elle s'appuie sur le même générateur, le même `ClusterDataset`, le même DualEncoderCNN radio et le même trainer que les autres expériences.

Les cinq configurations sont dans `configs/simulated_rr/hybrid_dual_radio/`. Depuis la racine du projet :

```sh
# Préparer et vérifier les cinq plis sans entraîner :
./train_hybrid_rr_5folds.sh --prepare-only

# Lancer les cinq entraînements successifs :
./train_hybrid_rr_5folds.sh

# Un seul entraînement :
./train_visible_rr.sh --config clusterprep/configs/simulated_rr/hybrid_dual_radio/fold_0.json

# Après choix du modèle sur la validation :
./train_visible_rr.sh --evaluate-real results/hybrid_rr_dual_radio/A/fold_0/training/NOM_DU_RUN
```

Le lanceur partagé garde son nom historique `train_visible_rr.sh`, mais la stratégie est déterminée par la configuration. Les nouveaux fichiers combinent `real_registry` (partitions réelles figées) et `random_selection` (tirage des simulations). Il n'est pas nécessaire de modifier le code pour choisir le pli.

## Population et folds

Les partitions réelles sont exactement celles du registre `data/real_rr/splits/registry.json`, créé pour la stratégie 100 % réelle : même train, même validation et même test pour chaque pli. Le test fixe contient **4 RR + 38 nRR réels**. Ce protocole permet une comparaison sur un même test avec la stratégie 100 % réelle ; il ne partage pas le test historique de 58 amas des anciens entraînements simulés.

Les simulations reprennent le tirage déterministe de la stratégie aléatoire : seed 42, **200 couples snapshot–amas et une projection par couple**. Toutes les projections tirées sont supposées positives, sans sélection selon la visibilité. Les identifiants numériques d'amas sont regroupés entre snapshots par prudence. Chaque groupe est en validation une fois sur les cinq plis, et ses projections ne traversent pas les partitions. Aucune simulation ne va dans le test.

| Fold | Train : RR réels / RR simulés / nRR réels | Validation : RR réels / RR simulés / nRR réels | Test : RR réels / nRR réels |
| --- | --- | --- | --- |
| 0 | 13 / 158 / 119 | 3 / 42 / 30 | 4 / 38 |
| 1 | 13 / 156 / 119 | 3 / 44 / 30 | 4 / 38 |
| 2 | 13 / 162 / 119 | 3 / 38 / 30 | 4 / 38 |
| 3 | 13 / 160 / 119 | 3 / 40 / 30 | 4 / 38 |
| 4 | 12 / 164 / 120 | 4 / 36 / 29 | 4 / 38 |

Les références de bruit empirique sont exclusivement les **nRR réels du train du pli**, jamais les RR réels ni la validation ni le test. Les images simulées conservent la recette physique de l'étude et le même prétraitement radio que les réels. Les pondérations de classes restent celles du trainer existant ; aucun équilibrage supplémentaire réel/simulé n'est ajouté.

## Sorties et analyse

Les sorties sont isolées dans `results/hybrid_rr_dual_radio/A/fold_N/`. Le registre aléatoire est figé dans `results/hybrid_rr_dual_radio/random_registry.json`. Le fichier `mixed_splits.json` conserve l'empreinte du registre réel et les partitions mixtes. Les anciens résultats ne sont pas modifiés.

Le modèle reste un DualEncoderCNN à un seul encodeur radio, 128×128, sur MPS, avec 200 epochs maximum et early stopping. Aucun test n'est évalué par défaut durant l'entraînement. L'option `--evaluate-real` recharge le checkpoint choisi sans réentraînement. Le notebook `notebooks/analyse_trainings.ipynb` lit cette nouvelle racine, les folds et les évaluations réelles séparées comme pour les autres stratégies.

Si le registre réel est absent sur une autre machine, le préparer d'abord avec `./train_real_rr_5folds.sh --prepare-only`. Changer de population ou de séparation nécessite de nouveaux dossiers de splits/sorties ; les empreintes interdisent de modifier silencieusement une expérience figée.

La sélection du faisceau exige une résolution équivalente `sqrt(BMAJ × BMIN)` comprise entre 4 et 8 secondes d’arc. Le générateur conserve les tirages historiques compatibles et remplace les tirages incompatibles de manière déterministe parmi les références admissibles du train. Le fichier `reference_selection.json` dans chaque pli trace cette politique et les références exclues. Les références exclues de la sélection du faisceau restent dans le pool de calibration du bruit et dans les partitions réelles. Les FITS déjà générés et vérifiés sont réutilisés : il suffit de relancer le même script après une interruption.
