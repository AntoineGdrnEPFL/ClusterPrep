# Revue de toutes les projections HDF5

Depuis la racine du projet :

```sh
./review_all_rr.sh
```

Le script inventorie tous les groupes `Halo*` des fichiers `.hdf5` et `.h5` dans `simulated_RR`, puis traite leurs projections x, y et z. Il applique la même observation LoTSS, le bruit empirique et la préparation CNN que le pilote. S099 est observé à z = 0,1 (snapshot simulé à z = 0). Le score sert à ordonner la revue, pas à décider automatiquement de la présence d'un RR.

Les décisions de `candidate_RR_simulated/annotations*.csv` sont fusionnées par identifiant de projection et date de modification. Un conflit à date égale arrête le traitement. Les exports `annotated_candidates*.csv` permettent de retrouver les aperçus et métadonnées d'origine. Les sources restent intactes. Toutes les catégories d'annotation, y compris « Uncertain / review later », empêchent le recalcul de la projection correspondante ; les deux autres projections du même amas restent traitées si nécessaire.

Les nouveaux résultats et décisions sont enregistrés dans `results/rr_visibility_all`. Chaque projection est sauvegardée immédiatement dans un fichier JSON, et le catalogue est actualisé toutes les 25 nouvelles projections et à la fin. Relancer la même commande reprend les calculs sans refaire les aperçus valides. Les empreintes des entrées, du code, de la calibration et de la configuration empêchent de mélanger des recettes différentes. Les annotations modifiées dans la nouvelle interface sont conservées à la reprise.

Après le calcul, Streamlit démarre sur **http://localhost:8505**, accessible uniquement depuis cette machine. Sélectionner « Unannotated » dans le filtre « Annotation status » pour poursuivre la revue. Cliquer « Save decision » pour enregistrer chaque décision. Un seul processus par dossier de sortie est autorisé.

```sh
./review_all_rr.sh --dry-run                # inventaire, aucune observation
./review_all_rr.sh --limit 2 --no-serve     # essai avec deux nouvelles projections
./review_all_rr.sh --no-serve              # calcul seul
./review_all_rr.sh --serve-only            # réouvrir les résultats disponibles
./review_all_rr.sh --port 8506             # choisir le port
```

Options supplémentaires : `--source`, `--annotations`, `--output`, `--config`. Les fichiers découverts doivent avoir un identifiant de snapshot configuré avec une distance d'observation positive. Deux fichiers pour un même snapshot sont refusés afin d'éviter les collisions d'identifiants. Un identifiant d'amas est local au snapshot et n'affirme pas une identité physique entre snapshots.

Les erreurs de projection figurent dans `failures.csv` ; les autres projections continuent. Une annotation dont les anciens aperçus sont introuvables reste conservée et signalée, sans recalcul. `summary.json` indique si le catalogue est complet. Après une interruption, les derniers fichiers JSON restent réutilisables même si le catalogue CSV n'a pas encore été actualisé. Le traitement intégral peut prendre plusieurs heures selon la machine.
