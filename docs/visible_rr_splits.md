# Splits des RR simulés visibles

Depuis la racine du projet :

```sh
./prepare_visible_rr_splits.sh
```

Le script lit tous les CSV comportant `sample_id` et `annotation` dans `candidate_RR_simulated`, y compris `selected_projections_Full.csv`. Il déduplique par `(snapshot, halo_id, projection)` et résout les annotations par date : une décision négative plus récente invalide une ancienne sélection positive. Deux décisions contradictoires à la même date provoquent une erreur. Seules les décisions `Visible RR` sont retenues, avec `label=1`, `rr_target=1`, `labels=["RR"]`. Les projections marginales, incertaines ou non annotées ne sont pas ajoutées, même si une autre projection du même amas est visible.

Les fichiers sources et leurs empreintes sont vérifiés. Les splits sont construits avant toute augmentation : toutes les projections, réalisations futures et snapshots portant le même `halo_id` doivent rester dans le groupe attribué. Ce regroupement est conservateur ; les correspondances physiques entre snapshots restent non vérifiées.

Par défaut : seed 42, test fixe sur 20 % des groupes, puis validation croisée à 5 plis sur les groupes restants. Chaque groupe de développement apparaît une fois en validation. Les fractions portent sur les groupes, pas sur le nombre de projections ; elles ne sont pas stratifiées par snapshot. Pour une expérience sans validation croisée, utiliser simplement le pli 0, en conservant son test fixe.

Sortie : `clusterprep/data/simulated_rr/visible_splits/`.

- `registry.json` : sélection complète, provenance, empreinte et partitions figées.
- `selected_visible_rr.csv` : toutes les projections retenues, sans doublons.
- `fold_0.json` à `fold_4.json` : identifiants train, validation, test et groupes associés.
- `fold_N_train.csv`, `fold_N_validation.csv`, `fold_N_test.csv` : métadonnées directement joignables par `sample_id`.
- `summary.json` : nombres de groupes et projections par partition.

Dans chaque CSV, `hdf5_path`, `halo_id`, `projection` identifient l'entrée à charger avec `simulated_rr_physics.load_projection`. `redshift` est le redshift d'observation. Les images PNG colorisées de revue ne sont pas des tenseurs d'entraînement.

Ces manifestes définissent **la composante simulée positive**. Ils ne remplacent pas les `outer_split.json` du pipeline historique, qui organise des données réelles négatives et attend ensuite un manifeste de FITS générés. Pour ce pipeline, il faut adapter la génération/lecture à ces identifiants, ajouter les non-RR appropriés et respecter les groupes attribués. Le script ne lance ni génération d'images ni entraînement. Le test simulé mesure les performances sur simulations ; il ne remplace pas une évaluation sur des RR réels. Les références instrumentales utilisées lors d'une future génération doivent provenir du train du pli concerné.

Les annotations et les anciens splits ne sont pas modifiés. Une relance identique reproduit les mêmes sorties. Si les annotations, le code ou les paramètres changent, le registre figé refuse l'écrasement : choisir explicitement un nouveau dossier pour une nouvelle version du jeu de données.

```sh
./prepare_visible_rr_splits.sh --output clusterprep/data/simulated_rr/visible_splits_v2
./prepare_visible_rr_splits.sh --seed 42 --n-folds 5 --test-fraction 0.2
```
