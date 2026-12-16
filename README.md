# Sokoban Deep Q Learning

Dans Sokoban, le joueur doit placer chaque caisse sur une cible. Il peut pousser une seule caisse à la fois et ne peut pas la tirer. Une poussée dans un coin peut donc rendre le niveau impossible à terminer.

Ce projet compare trois agents sur les mêmes grilles. Deux réseaux **Double DQN** apprennent à choisir les poussées avec PyTorch. Le troisième agent utilise un **parcours en largeur (BFS)** pour chercher une solution complète. L’interface Pygame permet aussi de jouer soi-même.

## Démarrage rapide

Depuis la racine du projet, crée un environnement virtuel et active-le. Sous Windows avec PowerShell, utilise les commandes suivantes.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/play.py
```

Sous Linux ou macOS, remplace la commande d’activation par `source .venv/bin/activate`.

Le jeu démarre en mode manuel sur les niveaux de `data/non_training/`. Utilise les touches numériques pour changer de mode ou passe directement le nom de l’agent au lancement.

| Touche | Mode | Commande |
| --- | --- | --- |
| 1 | Manuel | `python src/play.py --agent human` |
| 2 | DQN autonome | `python src/play.py --agent dqn` |
| 3 | BFS | `python src/play.py --agent bfs` |
| 4 | DQN + BFS | `python src/play.py --agent dqn-bfs` |

Les flèches ou **Z Q S D** déplacent le personnage. **Espace** met la partie en pause, **R** recommence le niveau et **N** passe au suivant. **Tab** bascule la vue d’ensemble et **Échap** quitte le jeu.

Pour observer le DQN autonome sur une carte précise à cinq déplacements par seconde, lance cette commande.

```bash
python src/play.py --agent dqn --level-file data/non_training/medium/medium-15.txt --speed 5
```

## Comment les agents prennent leurs décisions

Les deux DQN choisissent **quelle caisse pousser et dans quelle direction**. Un parcours en largeur calcule ensuite le chemin du personnage jusqu’à la position nécessaire pour pousser la caisse. Une décision du réseau peut donc entraîner plusieurs déplacements.

| Agent | Comment choisit-il les poussées ? | Fichier de poids |
| --- | --- | --- |
| DQN autonome | Il apprend à partir de ses propres parties. | `models/dqn_push.pt` |
| DQN + BFS | Il apprend aussi à imiter des poussées issues de solutions BFS pendant l’entraînement. | `models/dqn_push_bfs.pt` |
| BFS | Il explore les états du jeu pour trouver une solution, dans la limite de 100 000 états. | Aucun |

Dans le mode **DQN + BFS**, le réseau reste seul responsable du choix des poussées en jeu. Si le réseau se trompe, le solveur ne prend pas le relais. Pour BFS, atteindre la limite de recherche sans trouver de solution ne prouve pas que le niveau est impossible.

## Entraîner les deux DQN

Chaque commande entraîne un nouveau réseau pendant 4 000 épisodes. Les deux commandes utilisent les niveaux de `data/training/` et la même graine aléatoire. La seconde active les démonstrations BFS avec `--bfs-demo`.

```bash
python src/train_push.py --episodes 4000 --pushes 60 --seed 7
python src/train_push.py --bfs-demo --episodes 4000 --pushes 60 --seed 7
```

Le chargeur retient 26 niveaux (11 faciles, 10 moyens et 5 difficiles). Il ignore `hard-02.txt`, qui contient cinq caisses pour quatre cibles. L’entraînement commence par les niveaux faciles. Les niveaux moyens rejoignent la sélection après 15 % des épisodes, puis les difficiles après 40 %. Les deux agents rejouent les trajectoires gagnantes pour apprendre de leurs réussites.

Les commandes enregistrent les poids aux chemins indiqués dans le tableau et les journaux dans `results/training_push.csv` et `results/training_push_bfs.csv`. Pour conserver une expérience précédente, choisis d’autres chemins avec `--model` et `--log`.

**Une poussée et un déplacement sont deux unités différentes.** Si le personnage marche trois cases puis pousse une caisse, cela compte pour une poussée à l’entraînement et quatre déplacements en jeu. Par défaut, `--pushes` limite l’entraînement à 60 poussées par épisode. L’option `--max-steps` limite le jeu à 500 déplacements et l’évaluation à 300.

## Comparer les agents sur des niveaux inédits

La commande suivante évalue les trois agents une fois par niveau. Elle produit un résumé et un fichier détaillé pour repérer les cartes sur lesquelles les agents échouent.

```bash
python src/evaluate.py --levels-dir data/non_training --csv results/three_agents_push.csv --details results/three_agents_push_levels.csv
```

Pour isoler une difficulté, utilise par exemple `--levels-dir data/non_training/hard`. Pour évaluer uniquement le DQN autonome, ajoute `--dqn-only`. Les options `--model` et `--bfs-model` permettent de sélectionner respectivement les poids du DQN autonome et du DQN + BFS.

### Résultats sur 19 niveaux inédits

| Agent | 1 200 épisodes | 4 000 épisodes | Réussite à 4 000 épisodes |
| --- | ---: | ---: | ---: |
| DQN autonome | 12 / 19 | 15 / 19 | 78,9 % |
| DQN + BFS | 10 / 19 | 13 / 19 | 68,4 % |

Les deux réseaux gagnent chacun trois niveaux par rapport aux [anciens modèles réévalués](results/comparison_1200.csv). Le BFS sans apprentissage résout 15 niveaux sur 19 (78,9 %). Le DQN autonome égale ce score en réussissant deux grilles difficiles (`hard-08` et `hard-09`) mais échoue sur `easy-15` et `medium-13`, que BFS résout.

Sur les 11 grilles réussies par les trois agents, BFS utilise en moyenne 19,8 déplacements, le DQN autonome 25,6 et le DQN + BFS 28,1. Ces résultats portent sur une seule graine d’entraînement.

Le [rapport complet](report/rapport.pdf) présente les courbes d’apprentissage et les résultats par difficulté.

Consulte le [résumé de cette évaluation](results/three_agents_push.csv) et le [détail par niveau](results/three_agents_push_levels.csv).

## Structure des dossiers

| Dossier | Responsabilité |
| --- | --- |
| [game](src/sokoban/game/) | Lecture des grilles, règles, poussées possibles et détection des blocages |
| [agents](src/sokoban/agents/) | Réseaux, choix des actions et recherche BFS |
| [training](src/sokoban/training/) | Entraînement des DQN par poussées dans [push.py](src/sokoban/training/push.py) |
| [evaluation](src/sokoban/evaluation/) | Mesures, exports CSV et graphiques |
| [ui](src/sokoban/ui/) | Boucle de jeu, commandes et affichage Pygame |
| [assets](assets/) | Textures du décor et du personnage |

## Lancer les tests

Pour exécuter les tests unitaires seuls, lance la première commande. La seconde inclut les tests d’intégration sur les niveaux du projet et nécessite `models/dqn_push.pt`.

```bash
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests -v
```

## Crédits

[CS175-Sokoban-AI](https://github.com/Nathan-H-Nguyen/CS175-Sokoban-AI), qui a servi de référence pour le développement de mon Sokoban avec Deep Q Learning.

[A cute little game character from bit era](https://opengameart.org/content/a-cute-little-game-character-from-bit-era) de Pav Creations, sous licence [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
