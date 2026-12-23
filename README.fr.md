# Générateur de photos de mots fléchés

*[English version](README.md)*

Génère des images qui ressemblent à des photos de grilles de mots fléchés prises au téléphone : page de magazine ou de journal posée sur une table, écriture au stylo ou au crayon, éclairage inégal, perspective, flou et bruit. Chaque image est annotée automatiquement.

Le projet ne résout pas les grilles. La solution figure dans les annotations parce que le générateur construit lui-même chaque grille.

**Langue :** le code, les options et les clés des annotations sont en anglais. Les données restent en français : définitions, réponses et textes imprimés sur les pages.

## Installation

Python 3.12 ou plus récent.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
```

Au premier lancement, le CSV des définitions (2 Mo) et les polices (4 Mo) sont téléchargés dans `.data/`. Leur version est figée et leur empreinte vérifiée.

## Utilisation

```
python -m arrowword --count 500 --seed 42 --output output --workers 4
```

| Option | Rôle | Défaut |
| --- | --- | --- |
| `-n`, `--count` | nombre d'images | 20 |
| `--rows`, `--cols` | taille de grille, fixe (`12`) ou tirée dans un intervalle (`10-15`), de 5 à 25 | `10-15`, `8-12` |
| `--seed` | graine aléatoire | 0 |
| `--output` | dossier de sortie, vide ou inexistant | `output` |
| `--split` | parts train/val/test | `80/10/10` |
| `--image-size` | grand côté des photos, en pixels | 2000 |
| `--preview` | écrit aussi une copie avec les annotations dessinées | non |
| `--workers` | images produites en parallèle | 1 |
| `--cache` | dossier des fichiers téléchargés | `.data` |

La même graine et les mêmes options donnent des fichiers identiques, quel que soit `--workers`, tant que les versions des bibliothèques ne changent pas.

## Fichiers produits

```
output/
  data.yaml                      configuration YOLO
  images/{train,val,test}/       photos JPEG
  labels/{train,val,test}/       boîtes YOLO
  annotations/{train,val,test}/  un JSON par image
  previews/                      avec --preview
```

Classes YOLO : `0` `letter_cell` (case lettre), `1` `clue_cell` (case définition), `2` `arrow` (flèche).

Chaque JSON contient :

- `grid` : nombre de lignes et de colonnes, et contour dans la photo ;
- `cells` : ligne, colonne, type (`letter` ou `clue`), `solution` et `visible_letter` (`null` si la case est vide sur la photo) ;
- `clues` : texte d'origine et texte imprimé, position de chaque ligne de texte, flèche (`type`, `exit`, `reading`, `bent`), réponse et liste de ses cases ;
- `solution` : la grille complète, `#` pour une case définition ;
- `fill` : `empty` (vide), `partial` (partielle) ou `full` (complète).

Chaque position est donnée en pixels sous deux formes : `quad` (coins haut-gauche, haut-droit, bas-droit, bas-gauche) et `box` (`x0, y0, x1, y1`). Les positions passent par le même modèle d'appareil photo que l'image : perspective, rotation, courbure de la page et distorsion de l'objectif.

## Fonctionnement

| Module | Rôle |
| --- | --- |
| `data.py` | téléchargement et lecture des définitions et des polices |
| `grid.py` | placement des cases, remplissage par retour arrière, validation |
| `render.py` | dessin de la page imprimée et de l'écriture |
| `photo.py` | appareil photo, table, stylo, lumière, flou, bruit, JPEG |
| `export.py` | YOLO, JSON et aperçus |
| `cli.py` | ligne de commande |

Les définitions du split `test` du CSV n'apparaissent que dans les images de test. Elles sont trop peu nombreuses pour remplir des grilles entières : les images de test contiennent donc aussi des définitions de `train`. Le champ `source.split` de chaque définition permet de les distinguer.

## Limites

- Les images restent synthétiques. Gardez quelques vraies photos annotées à la main pour mesurer les résultats d'un modèle.
- L'écriture vient de neuf polices, déformées lettre par lettre. Elle est moins variée que celle de vrais joueurs.
- La grille est toujours entière dans le cadre, et aucun objet ne la recouvre.

## Tests

```
python -m pytest
```

Ils vérifient la validité des grilles, l'alignement des annotations (des repères photographiés sont retrouvés dans les pixels de l'image), la reproductibilité et la ligne de commande.

## Crédits

- Définitions : [La Petite Case](https://www.lapetitecase.fr), jeu de données [mots-fleches-definitions](https://huggingface.co/datasets/lapetitecase/mots-fleches-definitions), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Les définitions de plus de 36 caractères sont écartées et certaines sont imprimées en capitales. Conservez ce crédit si vous diffusez les images.
- Polices : [Google Fonts](https://github.com/google/fonts), licence SIL Open Font License.
