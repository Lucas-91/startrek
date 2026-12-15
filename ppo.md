# Start Trek - Lunar Lander : partie PPO

Ce document présente l'implémentation du **PPO** (Proximal Policy Optimization) pour l'environnement `LunarLander-v3` de Gymnasium. Tout le détail du code, des courbes et des mesures se trouve dans le notebook `ppo.ipynb`. La partie DQN est traitée séparément dans `dqn.ipynb`.

**Objectif du sujet** : un agent qui atterrit seul, avec un score moyen d'au moins **200** sur 100 épisodes consécutifs, sans exploration.

**Résultat en bref** : sur 4 seeds, le PPO obtient un score moyen de **240.9** sur 100 épisodes sans exploration (écart-type entre seeds 34.9). Trois seeds sur quatre dépassent 200 ; la seed principale (42) reste légèrement en dessous, à 185.1. L'agent aléatoire, lui, obtient -174.8.

---

## 1. Environnement et outils

| Outil | Rôle |
|---|---|
| Python | langage du projet |
| Gymnasium (extra `box2d`) | simulateur Lunar Lander |
| PyTorch (CPU) | réseaux acteur et critique |
| NumPy | calculs, seeds, statistiques |
| Matplotlib | courbes et distributions |
| JupyterLab | notebooks |


**Installation** (PyTorch en version CPU, suffisante pour ce problème) :

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "gymnasium[box2d]" numpy matplotlib jupyterlab
```

Sous Python 3.14, `box2d-py` est compilé à l'installation et demande `swig`, `g++` et `python3-devel`.

---

## 2. Référence : agent aléatoire

Avant tout entraînement, un agent qui choisit ses actions au hasard donne le score à battre et vérifie que les logs fonctionnent (100 épisodes, seed 42).

| Mesure | Valeur |
|---|---|
| Score moyen | -174.8 (écart-type 102.7) |
| Pas moyens par épisode | 90 |
| Causes de fin | 91 crashs, 9 sorties d'écran |

Aucun atterrissage réussi : l'agent aléatoire tombe en environ 90 pas, bien avant la limite de pas.

---

## 3. Fonctionnement du PPO

Le PPO est une méthode **basée sur la politique** : le réseau apprend directement la probabilité de chaque action, et l'agent tire son action dans cette distribution (l'exploration est intégrée, pas besoin d'epsilon-greedy).

| Élément | Rôle |
|---|---|
| Acteur | réseau qui donne la probabilité de chaque action pour un état |
| Critique | réseau qui estime la valeur V(s) d'un état |
| Rollout | lot d'expériences collectées par la politique actuelle, utilisé pour quelques mises à jour puis jeté |
| Avantage (GAE) | mesure si une action a fait mieux ou moins bien que ce que prévoyait le critique |
| Ratio et clipping | ratio des probabilités nouvelle / ancienne politique, limité à `[1 - eps, 1 + eps]` |
| Entropie | mesure du caractère aléatoire de la politique ; un bonus évite qu'elle devienne trop sûre d'elle trop tôt |

**Perte combinée** (trois termes) :

1. **perte politique** : ratio clippé, qui pousse vers les actions à avantage positif sans trop s'éloigner de la politique qui a collecté les données ;
2. **perte de valeur** : erreur quadratique (MSE) entre la valeur prédite et le retour ;
3. **bonus d'entropie** : soustrait de la perte pour garder de l'exploration.

`loss = policy_loss + vf_coef * value_loss - ent_coef * entropy`

### Rollout storage

Le PPO n'utilise **pas de replay buffer** : il n'apprend que de ce que sa politique actuelle vient de jouer, puis vide le stockage. À chaque pas, on garde : état, action, log-probabilité de l'action, valeur du critique, récompense, `terminated` et `dones`. Les données sont stockées dans des tenseurs de taille fixe, groupés par élément (format prêt pour le réseau).

### `terminated` et `truncated`

Les deux cas sont traités différemment, comme l'exige le sujet :

- `terminated` : vraie fin de l'épisode, il n'y a plus de futur.
- `truncated` : épisode simplement coupé au nombre maximum de pas. Le calcul des avantages est coupé à cet endroit, mais on ajoute `gamma * V(état final)` à la récompense du dernier pas pour ne pas considérer le futur comme nul.

---

## 4. Choix d'implémentation

- **Deux réseaux séparés** (acteur et critique) plutôt qu'un réseau à deux têtes : plus simple pour un problème de cette taille, et l'apprentissage de la valeur n'interfère pas avec celui de la politique.
- **Architecture** : 2 couches cachées de 64 neurones, activation `Tanh`.
- **Initialisation orthogonale** : la dernière couche de l'acteur a un gain de 0.01, donc la politique de départ est presque uniforme (entropie proche de ln 4 = 1.386) ; celle du critique a un gain de 1.0.
- **Avantages normalisés** par mini-batch, pour stabiliser l'apprentissage.
- **Gradient borné** (`max_grad_norm`) et optimiseur Adam.
- **Budget en nombre de pas** (500 000) et non en épisodes, pour comparer proprement avec le DQN.
- **Évaluation régulière sans exploration** (action la plus probable, 10 épisodes) sur des seeds différentes de l'entraînement, avec conservation du meilleur modèle.
- **Évaluation finale** sur 100 épisodes avec des seeds (20 000 à 20 099) différentes de celles qui servent à choisir le meilleur modèle, pour ne pas obtenir un score trop optimiste.

### Hyperparamètres

| Hyperparamètre | Valeur | Raison |
|---|---|---|
| `rollout_length` | 2048 | assez de pas pour couvrir plusieurs épisodes avant chaque mise à jour |
| `epochs` | 10 | réutilise chaque rollout sans trop s'éloigner de la politique qui l'a collecté |
| `minibatch_size` | 64 | mises à jour fréquentes et stables |
| `gamma` | 0.99 | un atterrissage dure une centaine de pas : la récompense finale (+100 / -100) doit compter |
| `gae_lambda` | 0.95 | compromis habituel entre biais et variance |
| `clip_eps` | 0.2 | limite le changement de politique à chaque mise à jour |
| `vf_coef` | 0.5 | poids de la perte de valeur |
| `ent_coef` | 0.01 | petit bonus d'exploration |
| `lr` | 3e-4 | valeur usuelle avec Adam |
| `max_grad_norm` | 0.5 | borne le gradient |

Seed principale : **42** (convention). Seeds de l'étude de robustesse : 42, 1, 2, 3.

---

## 5. Résultats (seed 42)

Évaluation du meilleur modèle sur **100 épisodes consécutifs sans exploration** :

| Mesure | PPO | Agent aléatoire |
|---|---|---|
| Score moyen | **185.1** (écart-type 100.2) | -174.8 (écart-type 102.7) |
| Médiane | 233.9 | - |
| Minimum / maximum | -51.7 / 275.2 | - |
| Épisodes >= 200 | 76 / 100 | 0 / 100 |
| Causes de fin | 77 `at_rest`, 20 `crash`, 3 `truncated` | 91 `crash`, 9 `out_of_viewport` |

**Lecture** :

- La progression par rapport à l'agent aléatoire est très nette.
- La moyenne (185.1) est légèrement **sous le seuil de 200** : l'environnement n'est pas considéré comme résolu avec cette seed.
- La médiane (233.9) et les 76 épisodes au-dessus de 200 montrent que l'atterrissage est réussi dans la majorité des cas ; la moyenne est tirée vers le bas par une minorité d'échecs (20 crashs, minimum à -51.7).
- Les 3 épisodes tronqués montrent que, dans de rares cas, l'agent reste en l'air sans se décider à atterrir.
- Les courbes d'entraînement (étape 7 du notebook) montrent un plateau du score d'évaluation à partir d'environ 250 000 pas : les pas suivants n'apportent presque rien (lecture approximative sur le graphique).

---

## 6. Plusieurs seeds

Même entraînement (500 000 pas) et même évaluation (100 épisodes sans exploration) pour chaque seed.

| Seed | Score moyen | Écart-type | Épisodes >= 200 | Pas pour atteindre 200 (évaluation) | Temps (min) |
|---|---|---|---|---|---|
| 42 | 185.1 | 100.2 | 76 | 225 280 | 23.1 |
| 1 | 239.2 | 70.4 | 88 | 225 280 | 22.5 |
| 2 | 262.3 | 52.0 | 96 | 389 120 | 12.3 |
| 3 | 276.8 | 25.6 | 99 | 163 840 | 12.3 |

**Moyenne des seeds : 240.9** (écart-type entre seeds 34.9).

- Trois seeds sur quatre dépassent 200. La seed 42, notre seed principale, est la moins bonne : son résultat n'est donc pas représentatif de ce que l'algorithme donne en général avec ce réglage, et il est conservé tel quel.
- Les meilleures seeds sont aussi les plus régulières : l'écart-type des scores passe de 100.2 (seed 42) à 25.6 (seed 3), ce qui veut dire moins d'échecs isolés.
- Les nombres de pas pour atteindre 200 viennent d'évaluations sur 10 épisodes seulement : ils sont bruités.
- Les temps d'entraînement (12 à 23 min pour le même budget) dépendent de la charge de la machine, pas de l'algorithme : ils ne servent pas de critère de comparaison.

---

## 7. Expérience comparative : longueur du rollout

Hypothèse : un rollout court met à jour la politique plus souvent mais avec des estimations plus bruitées ; un rollout long est plus stable mais apprend moins vite par pas collecté. Seule la valeur de `rollout_length` change, avec la même seed (42) et le même budget.

| `rollout_length` | Score moyen | Écart-type | Épisodes >= 200 | Pas pour atteindre 200 |
|---|---|---|---|---|
| 512 | 95.0 | 120.1 | 29 | jamais atteint |
| 2048 (base) | 185.1 | 100.2 | 76 | 225 280 |
| 4096 | 198.7 | 90.6 | 78 | 266 240 |

- **512** est nettement défavorable : score moyen de 95.0 et seuil de 200 jamais atteint en évaluation. Explication possible (hypothèse non vérifiée) : un rollout court ne couvre qu'un ou deux épisodes, donc les estimations d'avantages sont plus bruitées.
- **2048 et 4096** sont proches (13.6 points d'écart) : avec une seule seed et un écart-type entre seeds de 34.9, on ne peut pas les départager. La variante 4096 a connu une chute passagère très forte au début de l'entraînement (environ -3300 en évaluation) avant de se rétablir.
- On garde 2048 comme valeur de base, car il fonctionne bien sur les 4 seeds ; allonger le rollout à 4096 est une piste à confirmer sur plusieurs seeds.

---

## 8. Comparaison avec le DQN

*À compléter avec les résultats de `dqn.ipynb` (mêmes seeds, même évaluation sur 100 épisodes).*

| Critère | DQN | PPO |
|---|---|---|
| Score moyen sur 100 épisodes | à compléter | 185.1 (seed 42) ; 240.9 en moyenne sur 4 seeds |
| Stabilité entre seeds | à compléter | écart-type entre seeds de 34.9 ; 3 seeds sur 4 au-dessus de 200 |
| Pas nécessaires pour atteindre 200 | à compléter | de 163 840 à 389 120 selon la seed |
| Temps d'entraînement | à compléter | de 12.3 à 23.1 min (500 000 pas) |
| Réutilisation des données | replay buffer : chaque expérience est réutilisée | rollout : données jetées après chaque mise à jour |
| Exploration | epsilon-greedy | politique stochastique + bonus d'entropie |

On s'attend à ce que le DQN, qui réutilise ses données, apprenne avec moins de pas, et à ce que le PPO soit plus stable : ce sont des hypothèses, à confirmer avec les mesures des deux notebooks.

---

## 9. Limites et pistes

**Limites**

- Seulement 4 seeds, et une seule seed par variante pour l'expérience sur le rollout.
- Le meilleur modèle est choisi sur 10 épisodes d'évaluation : le score de la courbe est un peu optimiste (la courbe de la seed 42 dépasse 200 alors que son score final sur 100 épisodes est de 185.1), d'où l'évaluation finale sur d'autres seeds.
- Une seule expérience comparative, sur un seul hyperparamètre.
- La comparaison avec le DQN reste à faire.

**Pistes**

- Répéter 2048 et 4096 sur plusieurs seeds pour confirmer l'effet de la longueur du rollout.
- Essayer un taux d'apprentissage décroissant ou un autre `ent_coef`.
- Un budget plus long semble moins prometteur : le score d'évaluation atteint un plateau.
- Utiliser des environnements vectorisés pour accélérer l'entraînement (le sujet note que le PPO en profite beaucoup).

---

## 10. Fichiers du projet

| Fichier | Contenu |
|---|---|
| `ppo.ipynb` | notebook complet (code, explications, courbes, mesures) |
| `models/` | modèles PPO sauvegardés ; `ppo_seed42.pt` est le `state_dict` d'un `ActorCritic(state_dim=8, n_actions=4, hidden=64)` |
| `results/` | logs d'entraînement (JSON), évaluations et graphiques |
| `bonus/` | GIF d'un atterrissage (épisode choisi parmi 20, donc non typique) |
| `model.py` | script d'évaluation prévu par le sujet (**à ajouter**) : charge un modèle `dqn` ou `ppo` et le fait jouer dans une fenêtre, sans exploration |

Usage prévu de `model.py` :

```
python model.py ALGO MODEL [EPISODES]
```

- `ALGO` : `dqn` ou `ppo`
- `MODEL` : chemin du fichier de modèle sauvegardé
- `EPISODES` : nombre d'épisodes (1 par défaut)

Le script doit afficher le score de chaque épisode, écrire ses erreurs sur la sortie d'erreur et quitter avec le code 84 en cas d'erreur (0 sinon).
