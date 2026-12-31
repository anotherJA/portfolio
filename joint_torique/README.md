# Écrasement d'un joint torique

Un anneau d'élastomère écrasé entre deux surfaces doit retenir un fluide. L'élastomère relaxe :
à écrasement fixé, la force de contact diminue avec le temps.

Les paramètres sont illustratifs (ordre de grandeur d'un NBR), pas des mesures.

## Modèle
- Section en déformation plane, écrasée par des plans rigides.
- Élastomère néo-hookéen quasi incompressible, formulation mixte déplacement-pression (P2/P1).
- Viscoélasticité de Simo (série de Prony).
- Contact par pénalisation, sans frottement.
- FEniCSx, maillage Gmsh.

## Lancer
```
conda env create -f environment.yml
conda activate fenicsx-clean
python check_env.py     # vérifie l'environnement
python validate.py      # comparaisons aux solutions analytiques
python main.py          # un calcul, paramètres dans parameters.py
```
Sur un cluster SLURM : `sbatch submit_serial.sh` ou `sbatch submit_sweep.sh` (adapter partition et QOS).

## Résultats présentés sur le site
Joint rond de 3,53 mm, écrasement de 20 %, module de cisaillement de 2 MPa.
`parameters.py` utilise 2,5 MPa par défaut : mettre `mu0 = 2.0e6` pour le calcul élastique à 2 MPa
(`prony_g` et `prony_tau` vides, `lc_fine = 2.5e-5`).

## État du code
- Compression du joint rond à 20 % : contact vérifié face à la théorie de Hertz.
- Les validations de `validate.py` restent à relancer avec la version actuelle du solveur de contact.
- Sections D et X (`compare.py`, `x_ratio.py`, `x_evolution.py`) : en développement, résultats non validés.

## Fichiers
| Fichier | Rôle |
|---|---|
| `parameters.py` | paramètres |
| `layout.py`, `mesh_generation.py` | géométrie et maillage |
| `constitutive.py`, `fem_utils.py`, `solvers.py`, `simulation.py` | modèle et résolution |
| `analytical.py`, `validate.py` | références analytiques et vérifications |
| `metrics.py`, `postprocessing.py` | grandeurs de contact et figures |
| `main.py`, `main_sweep.py` | un calcul, un balayage |
| `compare.py`, `ranking.py`, `x_ratio.py`, `x_evolution.py` | comparaison des sections |
| `diag_contact.py` | diagnostic du blocage de la section en X |
