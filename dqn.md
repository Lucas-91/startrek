# Documentation de `dqn.ipynb`

Agent **DQN** (Deep Q-Network) qui apprend à poser un module lunaire dans l'environnement `LunarLander-v3` de Gymnasium. Projet Epitech *Start Trek (Lunar Lander)*.

## 1. Objectif

Entraîner un agent par apprentissage par renforcement pour qu'il atterrisse seul, et le **valider** selon le critère du sujet : une moyenne d'au moins **200** sur **100 épisodes consécutifs, sans exploration**.

Le notebook contient : l'agent (réseau, mémoire de rejeu, apprentissage), une baseline aléatoire, la boucle d'entraînement avec évaluation régulière et sauvegarde du meilleur modèle, et les courbes d'analyse.

## 2. Prérequis et exécution

**Bibliothèques** (toutes autorisées par le sujet) : `gymnasium[box2d]`, `torch`, `numpy`, `matplotlib`, `jupyterlab`.

**Exécution** : lancer les cellules **dans l'ordre, de haut en bas** (ou *Restart Kernel and Run All*). Les cellules dépendent les unes des autres : `agent`, `env`, `eval_env` et `history` sont réutilisés plus bas.

**Fichier produit** : `dqn_model.pt` (poids du réseau principal, créé pendant l'entraînement). C'est ce fichier que lit `model.py` :

```bash
python model.py dqn dqn_model.pt 5
```

## 3. Structure du notebook

| Section | Contenu |
|---|---|
| Imports | `gymnasium`, `torch`, `numpy`, `random`, `collections` |
| Environnement | création de `env`, lecture de la taille d'état (8) et du nombre d'actions (4) |
| Hyperparamètres | une cellule de valeurs |
| Réseaux de neurones | classes `ANN` et `ReplayMemory` |
| Agent | classe `Agent` (choix d'action, apprentissage, sauvegarde) |
| Création de l'agent | instanciation avec la graine 42 |
| Boucle d'entraînement | outils, baseline aléatoire, fonction `train`, lancement |
| Courbes | `plot_training` et statistiques de fin d'épisode |

## 4. Environnement

```python
env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=False, ...)
```

- 4 actions discrètes : 0 ne rien faire, 1 moteur gauche, 2 moteur principal, 3 moteur droit.
- État de 8 valeurs : `x`, `y`, `v_x`, `v_y`, `theta`, `theta_dot`, contact jambe gauche, contact jambe droite.
- La taille de l'état et le nombre d'actions sont **lus dans l'environnement**, pas écrits en dur.
- Un second environnement `eval_env` (mêmes réglages) sert uniquement à l'évaluation. Il n'est pas affiché : l'affichage est fait par `model.py`.

## 5. Hyperparamètres

| Paramètre | Valeur | Rôle |
|---|---|---|
| `learning_rate` | 5e-4 | pas de l'optimiseur Adam |
| `minibatch` | 150 | nombre d'expériences par mise à jour |
| `gamma` | 0.99 | facteur d'actualisation des récompenses futures |
| `replay_buffer_size` | 100000 | capacité de la mémoire de rejeu |
| `interpolation_parameter` (`tau`) | 1e-3 | vitesse de la mise à jour douce du réseau cible |
| `learn_every` | 4 | une mise à jour tous les 4 pas |
| `number_episodes` | 5000 | budget maximum d'épisodes |
| `epsilon_starting_value` | 1.0 | exploration au départ (100 % aléatoire) |
| `epsilon_ending_value` | 0.01 | plancher de l'exploration |
| `epsilon_decay_value` | 0.995 | facteur appliqué à ε à chaque épisode |
| seed | 42 | graine de l'agent et du premier `reset` |

ε atteint son plancher vers l'épisode 919 (`ln 0.01 / ln 0.995`).

> Ce tableau décrit le rôle de chaque valeur. Les **raisons** de ces choix (demandées par le sujet) ne sont pas encore écrites dans le notebook.

## 6. Composants

### `ANN` : le réseau

Perceptron multicouche : `8 → 64 → 64 → 4`, activations ReLU. Il prend un état et renvoie une **Q-valeur par action**. Les couches s'appellent `fc1`, `fc2`, `fc3` : ces noms doivent rester identiques dans `model.py` pour que le fichier de poids se recharge.

### `ReplayMemory` : la mémoire de rejeu

- `push(event)` ajoute une expérience `(state, action, reward, next_state, done)` ; au-delà de la capacité, la plus ancienne est supprimée.
- `sample(batch_size)` tire un lot **aléatoire** et le renvoie sous forme de tenseurs groupés par élément (prêts pour le réseau).
- `__len__()` donne le nombre d'expériences stockées.

Tirer au hasard casse la corrélation entre pas consécutifs et permet de réutiliser chaque expérience plusieurs fois.

### `Agent`

| Méthode | Rôle |
|---|---|
| `__init__` | fixe les graines, crée le réseau principal (`local_qnetwork`), le réseau cible (`target_qnetwork`, copie du principal), l'optimiseur Adam et la mémoire |
| `step(...)` | stocke l'expérience et, tous les `learn_every` pas (si la mémoire contient au moins `minibatch` expériences), tire un lot et appelle `learn`. Renvoie la loss, sinon `None` |
| `get_action(state, epsilon, evaluate)` | epsilon-greedy : action aléatoire avec probabilité ε, sinon la plus grande Q-valeur. Avec `evaluate=True`, toujours la meilleure action |
| `learn(experiences)` | calcule la cible de Bellman avec le réseau cible, la perte MSE, la rétropropagation, puis la mise à jour douce |
| `soft_update(...)` | `cible ← tau × principal + (1 − tau) × cible` |
| `save(path)` / `load(path)` | sauvegarde / recharge les poids du réseau principal |

**Cible d'apprentissage** :

```
cible = r + gamma × max_a' Q_cible(s', a') × (1 − done)
```

Si l'épisode s'est vraiment terminé (`done = 1`), il n'y a plus de futur : la cible est simplement `r`.

**`terminated` contre `truncated`** : l'agent reçoit `terminated` seulement. Un épisode *tronqué* (limite de pas) a été coupé, pas terminé : son futur existe, donc la cible doit le prendre en compte.

## 7. Outils d'évaluation

- **`termination_reason(env, state, terminated, truncated)`** : donne la raison de fin en lisant l'état interne de l'environnement. Valeurs : `at_rest` (atterrissage réussi), `crash`, `out_of_viewport`, `truncated`. L'ordre des tests suit celui des récompenses de Gymnasium.
- **`play(env, choose_action, n_episodes, seed)`** : joue `n` épisodes complets, renvoie scores, durées et raisons de fin.
- **`evaluate(agent, env, n_episodes, seed)`** : évaluation **sans exploration**, avec les graines `EVAL_SEED + i` (mêmes situations à chaque évaluation, donc comparables).
- **`moving_average(x, window)`** : moyenne glissante qui ignore les `NaN` (utile pour la loss, vide au début).

## 8. Baseline aléatoire

Avant tout entraînement, un agent qui tire ses actions au hasard joue 100 épisodes. Il donne un score de référence et vérifie que le suivi des épisodes fonctionne.

Résultat : **−195,8 ± 111,3**, durée moyenne 95 pas, fins : 90 `crash` et 10 `out_of_viewport`.

## 9. Fonction `train`

Pour chaque épisode :

1. `reset` (graine fixée seulement au premier épisode).
2. À chaque pas : choisir une action (epsilon-greedy), la jouer, stocker l'expérience, apprendre si c'est le moment.
3. À la fin : enregistrer score, nombre de pas, raison de fin, ε utilisé et loss moyenne (`NaN` s'il n'y a pas eu d'apprentissage), puis faire décroître ε (`ε ← max(plancher, ε × 0.995)`).

**Évaluation périodique** : tous les 50 épisodes, l'agent joue 10 épisodes sans exploration. Si la moyenne bat la meilleure connue, les poids sont sauvegardés dans `dqn_model.pt` (meilleur modèle).

**Critère d'arrêt** : si cette évaluation rapide atteint 200, une **vérification sur 100 épisodes** est lancée. Si la moyenne vaut au moins 200, l'environnement est déclaré résolu, le modèle est sauvegardé et l'entraînement s'arrête.

**Retour** : `history` (listes par épisode, plus `train_time_s`), `eval_history` (épisode, moyenne, écart-type) et `solved`.

## 10. Courbes et statistiques

`plot_training` trace six graphiques : récompense par épisode (avec moyenne glissante sur 100), durée des épisodes, loss (MSE), ε, évaluation sans exploration (moyenne ± écart-type) et histogramme des raisons de fin. La cellule affiche aussi les statistiques de fin d'épisode en texte.

## 11. Résultats observés (seed 42)

| Mesure | Valeur |
|---|---|
| Baseline aléatoire (100 ép.) | −195,8 ± 111,3 |
| Épisodes joués avant résolution | 850 |
| Temps d'entraînement | 266 s (varie selon la machine) |
| Vérification finale (100 ép., sans exploration) | **216,6 ± 83,2** |
| Fins d'épisode pendant l'entraînement | 457 `at_rest` (53,8 %), 266 `crash` (31,3 %), 116 `truncated` (13,6 %), 11 `out_of_viewport` (1,3 %) |

Les évaluations rapides fluctuent beaucoup avant la fin (de −326 à 182 puis 107, −24, 167, 54, 136, 121 avant d'atteindre 226,6 à l'épisode 850). Elles reposent sur 10 épisodes seulement, donc elles sont bruitées.

## 12. Reproductibilité

- `Agent` fixe `random`, `numpy` et `torch` avec la graine donnée (42).
- Le premier `reset` de l'entraînement utilise la graine 42.
- L'évaluation utilise les graines `1000 + i`, identiques à chaque évaluation.
- Un nouvel entraînement avec les mêmes graines a redonné les mêmes épisodes, scores et vérification (850 épisodes, 216,6 ± 83,2). Seule la durée change selon la machine.

## 13. Limites connues

- **Biais de sélection** : le modèle est choisi sur les graines 1000 à 1009 puis vérifié sur 1000 à 1099, qui se recouvrent. Le 216,6 est donc probablement un peu optimiste. Une évaluation sur des graines jamais utilisées (par exemple à partir de 5000) est plus fiable. Une série de 20 épisodes avec `model.py` a donné une moyenne de 194,3, ce qui montre que l'agent est proche du seuil de 200 plutôt que nettement au-dessus.
- **Une seule seed (42)** : le sujet demande plusieurs seeds.
- **Pas d'expérience de comparaison** (un hyperparamètre ou une stratégie de mise à jour changé à la fois).
- **Pas d'évaluation finale dédiée** sur 100 épisodes avec histogramme des scores.
- **Pas de conclusion écrite** ni de justification des hyperparamètres.
- **Éléments inutilisés** : les imports `os`, `autograd`, `Variable`, `namedtuple`, et les variables `max_time_steps` (la limite de 1000 pas vient de l'environnement) et `scores_100_episode`. Deux variables de graine coexistent (`seed` et `SEED`).
- `ReplayMemory` supprime l'élément le plus ancien avec `del self.memory[0]`, lent sur une liste de 100 000 éléments ; un `deque(maxlen=...)` ferait la même chose plus vite.

## 14. Lien avec `model.py`

`model.py` recopie la classe `ANN` à l'identique et recharge `dqn_model.pt` pour faire jouer l'agent dans une fenêtre, sans exploration. Si l'architecture du réseau change dans ce notebook, la même modification doit être faite dans `model.py`.
