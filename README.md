# Start Trek - Lunar Lander

Projet EPITECH (B-SPE-312) : entraîner par apprentissage par renforcement un module lunaire à atterrir seul, dans l'environnement `LunarLander-v3` de Gymnasium.

Le projet est réparti en deux parties, chacune dans son notebook :

| Partie | Algorithme | Notebook | Responsable | État |
|---|---|---|---|---|
| 1 | PPO (Proximal Policy Optimization) | `ppo.ipynb` | Christy | terminé (voir les résultats ci-dessous) |
| 2 | DQN (Deep Q Network) | `dqn.ipynb` | Lucas | terminé (résultats à reporter ci-dessous) |

**Critère de réussite du sujet** : un score moyen d'au moins **200** sur 100 épisodes consécutifs, sans exploration.

---

## Contenu du dépôt

| Élément | Contenu |
|---|---|
| `ppo.ipynb` | notebook PPO complet : code, explications, courbes, mesures |
| `ppo.md` | documentation détaillée de la partie PPO (choix, hyperparamètres, résultats, limites) |
| `dqn.ipynb` | notebook DQN complet : code, explications, courbes, mesures |
| `models/` | modèles sauvegardés (PPO et DQN) ; `ppo_seed42.pt` est le meilleur modèle PPO de la seed principale |
| `results/` | logs d'entraînement, évaluations sur 100 épisodes et graphiques |
| `bonus/` | fichiers bonus (par exemple le GIF d'un atterrissage du PPO) |
| `model.py` | script d'évaluation demandé par le sujet (**à ajouter**) |
| `requirements.txt` | dépendances Python |

---

## Installation


```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "gymnasium[box2d]" numpy matplotlib jupyterlab
```


---


## Résultats

### PPO

Évaluation sur 100 épisodes consécutifs sans exploration, avec le même réglage et 500 000 pas d'entraînement :

| Seed | Score moyen | Écart-type | Épisodes >= 200 |
|---|---|---|---|
| 42 | 185.1 | 100.2 | 76 |
| 1 | 239.2 | 70.4 | 88 |
| 2 | 262.3 | 52.0 | 96 |
| 3 | 276.8 | 25.6 | 99 |

- **Moyenne des 4 seeds : 240.9** (écart-type entre seeds : 34.9). Trois seeds sur quatre dépassent 200 ; la seed 42, notre seed principale, reste légèrement sous le seuil.
- **Référence aléatoire** : -174.8 (écart-type 102.7), avec 91 crashs et 9 sorties d'écran sur 100 épisodes.
- **Expérience sur la longueur du rollout** (seed 42) : 512 pas est nettement défavorable (95.0), 2048 (185.1) et 4096 (198.7) sont proches et ne peuvent pas être départagés avec une seule seed.

Le détail, les courbes et les limites (peu de seeds, une seule seed par variante) sont dans `ppo.ipynb` et `ppo.md`.

### DQN

Évaluation sur 100 épisodes consécutifs sans exploration (graines 20 000 à 20 099, jamais vues à l'entraînement), avec un entraînement qui s'arrête dès que l'environnement est résolu :

| Seed | Score moyen | Écart-type | Épisodes >= 200 |
|---|---|---|---|
| 42 | 227.8 | 77.4 | 87 |

- **Une seule seed entraînée (42)** : on ne peut donc pas donner de moyenne entre seeds ni de stabilité. Les 87 épisodes sur 100 au-dessus de 200 se terminent tous par un atterrissage réussi (`at_rest`) ; les 13 autres sont 9 crashs et 4 épisodes tronqués (`truncated`).
- **Entraînement** : environnement résolu en 850 épisodes, soit 402 388 pas, en 268 s (environ 4,5 min). La vérification finale pendant l'entraînement donnait 216.6 ± 83.2 sur d'autres graines (1000 à 1099), qui ont aussi servi à choisir le modèle : le score du tableau est plus fiable.
- **Référence aléatoire** : -195.8 (écart-type 111.3), avec 90 crashs et 10 sorties d'écran sur 100 épisodes.
- **Pas d'expérience de comparaison pour l'instant** (hyperparamètre ou stratégie de mise à jour du réseau cible).

Le détail, les courbes et les limites (une seule seed, pas d'expérience de comparaison) sont dans `dqn.ipynb` et `dqn.md`.

### Comparaison PPO / DQN

| Critère | DQN | PPO |
|---|---|---|
| Score moyen sur 100 épisodes (± écart-type) | 227,8 ± 77,4 (seed 42) | 185.1 ± 100.2 (seed 42) ; 240.9 en moyenne sur 4 seeds |
| Stabilité entre seeds | non mesurée : une seule seed entraînée | écart-type entre seeds de 34.9 ; 3 seeds sur 4 au-dessus de 200 |
| Pas pour atteindre 200 en évaluation | 402 388 (épisode 850) | de 163 840 à 389 120 selon la seed |
| Temps d'entraînement | environ 4,5 min (268 s), jusqu'à la résolution | de 12.3 à 23.1 min pour 500 000 pas (varie avec la charge de la machine) |
| Réutilisation des données | replay buffer de 100 000 expériences, réutilisées plusieurs fois | rollout : données jetées après chaque mise à jour |
| Exploration | epsilon-greedy, ε de 1,0 à 0,01 | politique stochastique + bonus d'entropie |
---


