# Guide d'utilisation — AI Network Guardian

AI Network Guardian détecte le trafic réseau malveillant à partir
d'enregistrements de flux (*flows*). Ce guide explique comment installer le
projet, lancer la démonstration et relancer l'entraînement du modèle.

---

## 1. Prérequis

- **Python 3.12 ou plus récent** ([python.org](https://www.python.org/downloads/)).
  Sous Windows, cocher « Add Python to PATH » pendant l'installation.
- Le dossier du projet (dépôt GitHub cloné ou archive décompressée).
- Aucune connexion Internet n'est nécessaire après l'installation.

Les jeux de données, le modèle déjà entraîné et les rapports sont fournis avec
le projet : la démonstration fonctionne directement après l'installation.

---

## 2. Installation (une seule fois)

Ouvrir un terminal (PowerShell sous Windows) **dans le dossier du projet**, puis :

**1. Créer un environnement virtuel**

```powershell
python -m venv .venv
```

**2. L'activer**

```powershell
.venv\Scripts\Activate.ps1
```

Sous macOS ou Linux : `source .venv/bin/activate`.
Le préfixe `(.venv)` apparaît alors au début de la ligne de commande.

**3. Installer les dépendances et le projet**

```powershell
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

> À chaque nouvelle session de terminal, il suffit de refaire l'étape 2
> (activation) avant de lancer les commandes ci-dessous.

---

## 3. Lancer la démonstration

```powershell
python -m demo.server
```

Le navigateur s'ouvre automatiquement sur **http://127.0.0.1:8000/**.
Pour arrêter le serveur : **Ctrl + C** dans le terminal.

L'interface comporte trois onglets :

### Onglet « Live monitor » — surveillance en direct

1. Cliquer sur **▶ Start monitoring**.
2. Les 2 001 flux du jeu de test (jamais vus pendant l'entraînement) défilent
   dans l'ordre chronologique et sont classés par le modèle.
3. On observe :
   - le **flux de trafic** avec le score de risque, le verdict du modèle et
     la vraie étiquette ;
   - les **alertes** de menaces détectées ;
   - le **taux de bonnes réponses** et les erreurs (fausses alertes,
     attaques manquées).
4. Le menu **Speed** règle la vitesse ; **Reset** recommence la lecture.

### Onglet « Analyze a flow » — analyser un flux

- **Scénarios prêts à l'emploi** : un clic sur « Normal web browsing »,
  « DNS lookup », « Port scan probe », « Data exfiltration » ou
  « RDP brute force » remplit le formulaire et affiche le verdict.
- **Flux personnalisé** : saisir les champs (IP et ports source/destination,
  protocole, durée, paquets, octets envoyés/reçus, heure), puis cliquer sur
  **Analyze flow**.
- Le résultat indique le **score de risque**, le **verdict** (bénin ou menace)
  et les mesures qui sortent de la plage du trafic normal.

### Onglet « How the model works » — fonctionnement du modèle

- Les étapes du pipeline, de la donnée brute au modèle final.
- Les métriques sur le jeu de test : **précision, rappel, précision moyenne**,
  F1 et exactitude.
- La matrice de confusion, la **courbe précision-rappel** (avec le seuil
  choisi) et la courbe ROC.
- La comparaison des **dix modèles** testés (régression logistique, forêt
  aléatoire, extra trees, gradient boosting, vote et *stacking*, avec et sans
  pondération des classes).
- Les **tests de robustesse** : le bouton « Well-known ports only (hard cases) »
  montre les résultats sur les cas difficiles.

---

## 4. Relancer tout le pipeline (facultatif)

Pour refaire tout le traitement à partir des données brutes
(`data/raw/network_traffic.csv`) :

```powershell
python -m scripts.run_pipeline
```

Durée : quelques minutes. Les sept étapes s'exécutent dans l'ordre :

| Étape | Rôle |
| --- | --- |
| 1. Nettoyage | Vérifie le schéma, corrige les valeurs invalides, repère les valeurs aberrantes |
| 2. Transformation | Met les colonnes au bon type (dates, protocoles, ports, adresses IP) |
| 3. Découpage | Sépare les données en entraînement (80 %) et test (20 %) |
| 4. Enrichissement | Calcule de nouvelles variables (débits, ratios, plages de ports) et les encode |
| 5. Sélection des variables | Garde les variables utiles grâce à une forêt aléatoire (17 sur 24) |
| 6. Entraînement | Compare dix modèles, choisit le meilleur et son seuil, puis l'évalue une seule fois sur le test |
| 7. Robustesse | Vérifie que le modèle ne s'appuie pas sur des raccourcis (port, heure) |

Les résultats sont écrits dans `reports/` (métriques), `models/` (modèle
entraîné) et `plots/` (graphiques).

---

## 5. Consulter les notebooks (facultatif)

Le dossier `notebooks/` contient un notebook par étape (`01` à `07`), avec
les explications et les graphiques. On peut les ouvrir :

- dans **VS Code** (extension Jupyter), en choisissant l'environnement `.venv`
  comme noyau ;
- ou dans Jupyter : `python -m pip install notebook`, puis
  `python -m notebook`.

Exécuter les cellules de haut en bas.

---

## 6. Vérifier le projet (facultatif)

Lancer les tests automatiques :

```powershell
python -m unittest discover -s tests
```

Le message final `OK` indique que tous les tests réussissent.

---

## 7. Résultats attendus

Sur les 2 001 flux de test (dont 401 attaques), le modèle retenu
(*extra trees* avec pondération des classes) obtient :

| Précision | Rappel | Précision moyenne | Fausses alertes | Attaques manquées |
| ---: | ---: | ---: | ---: | ---: |
| 99,25 % | 99,00 % | 0,9997 | 3 | 4 |

- **Précision** : part des alertes qui sont de vraies attaques.
- **Rappel** : part des attaques effectivement détectées.

---

## 8. En cas de problème

| Problème | Solution |
| --- | --- |
| `python` n'est pas reconnu | Réinstaller Python en cochant « Add Python to PATH », ou utiliser `py` à la place de `python` |
| L'activation est refusée (« l'exécution de scripts est désactivée ») | Exécuter `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (uniquement pour ce terminal), puis réactiver |
| `No module named 'guardian'` ou `'fastapi'` | Vérifier que `(.venv)` est affiché, puis refaire l'étape 3 de l'installation |
| Le port 8000 est déjà utilisé | `python -m demo.server --port 8080`, puis ouvrir http://127.0.0.1:8080/ |
| Le navigateur ne s'ouvre pas | Ouvrir manuellement http://127.0.0.1:8000/ |
| « Model not found » au démarrage de la démo | Lancer d'abord `python -m scripts.run_pipeline` |

---

## 9. Organisation du projet

```text
data/          Données brutes et données préparées
guardian/      Code source du pipeline (une étape par fichier)
notebooks/     Un notebook par étape (01 à 07)
models/        Modèle entraîné
reports/       Métriques et rapports
demo/          Application de démonstration (serveur + page web)
tests/         Tests automatiques
docs/          Documentation (ce guide, support de présentation)
```
