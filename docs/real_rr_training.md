# Entraînement RR/nRR avec des données entièrement réelles

Cette stratégie ajoute des RR réels au train et à la validation, aux côtés des nRR réels. Elle ne charge aucune simulation et ne modifie pas les expériences précédentes. Elle réutilise `get_data_info_dict`, la fusion des labels, `binary_subtype_target`, `split_data_keys`, `ClusterDataset`, le DualEncoderCNN et `run_experiment`.

Les cinq configurations se trouvent dans `configs/real_rr/dual_radio/`. Depuis la racine du projet :

```sh
# Vérifier/figer les splits des cinq plis sans entraînement :
./train_real_rr_5folds.sh --prepare-only

# Entraîner successivement les cinq plis :
./train_real_rr_5folds.sh

# Entraîner seulement le pli 0 :
./train_real_rr.sh --config clusterprep/configs/real_rr/dual_radio/fold_0.json

# Tester le checkpoint choisi sur la validation, sans réentraînement :
./train_real_rr.sh --evaluate-real results/real_rr_dual_radio/fold_0/training/NOM_DU_RUN
```

## Séparation et labels

Les RR confirmés sont positifs ; les RH et NDE admissibles sont négatifs pour la tâche binaire RR. La politique `candidate_policy=ignore` exclut les cRR non confirmés ainsi que les amas sans cible binaire établie. Les labels sont fusionnés avant déduplication : une seule observation déterministe par identifiant d'amas est retenue.

Un test stratifié fixe d'environ 20 % des amas réels est réservé avec seed 42. Les 80 % restants sont répartis en cinq blocs stratifiés : quatre pour le train et un pour la validation. Toutes les partitions contiennent les deux classes. Chaque amas de développement est en validation exactement une fois, et aucun n'entre dans le test. Le code refuse les effectifs insuffisants pour ces contraintes.

Avec les données actuelles : 20 RR et 187 nRR, dont 4 RR et 38 nRR dans le test. Le pli 0 contient 13 RR + 119 nRR en train et 3 RR + 30 nRR en validation. Les effectifs des autres plis peuvent différer légèrement.

Ce **nouveau test diffère du test des expériences simulées**, où tous les RR réels étaient réservés au test. Les scores de ces deux protocoles ne sont pas directement comparables sur une population identique. Pour une comparaison contrôlée, il faudrait préparer de nouvelles expériences simulées utilisant ce même test réservé, sans réutiliser un RR de ce test en développement.

## Configuration et sorties

Le modèle est un `dual_encoder_cnn` avec `modalities: [radio]` : seul l'encodeur radio et la tête sont construits. Il conserve le prétraitement de l'étude (champ complet réduit à 128×128, normalisation `noise_referenced`) pour tous les amas. Les configs utilisent MPS, 200 epochs maximum, batch 16, early stopping sur la perte de validation et patience 50 ; elles sont modifiables comme les configs précédentes.

Les splits et leurs empreintes sont figés dans `data/real_rr/splits/registry.json` et `fold_N.json`. Une modification de la population, des paramètres de séparation ou du prétraitement nécessite un nouveau `split_dir`. Les résultats sont séparés sous `results/real_rr_dual_radio/fold_N/training/`.

Le test n'est pas évalué durant les cinq entraînements. La commande `--evaluate-real` recharge le checkpoint choisi et les paramètres sauvegardés, vérifie les entrées et écrit `real_test_evaluation.json` avec un seuil fixe de 0,5. Aucun ajustement n'est réalisé sur le test. Le notebook `notebooks/analyse_trainings.ipynb` reconnaît ces nouveaux runs, leurs folds et ce rapport de test ; utiliser la racine `results/real_rr_dual_radio`, puis `SPLIT="validation"` ou `SPLIT="test"`. Redémarrer le noyau après la mise à jour du module d'analyse.
