# 🚀 Guide de Démarrage Rapide

## 🎯 Deux Options Disponibles

### Option 1 : Version Démo (Recommandée pour tester rapidement)
Interface complète sans chargement de modèles - Parfait pour présenter l'UI

### Option 2 : Version Complète 
Avec détection et segmentation réelles (nécessite les modèles)

---

## ⚡ Démarrage Ultra-Rapide (Version Démo)

```powershell
# 1. Installer les dépendances minimales
pip install streamlit torch opencv-python Pillow numpy matplotlib pandas

# 2. Lancer l'application
streamlit run app.py
```

✅ C'est tout ! L'application s'ouvrira dans votre navigateur.

---

## 🔧 Installation Complète (Version avec Modèles)

### Étape 1 : Installer les dépendances

```powershell
# Exécuter le script d'installation
.\install.ps1
```

Ou manuellement :
```powershell
# Créer l'environnement virtuel
python -m venv venv
.\venv\Scripts\activate

# Installer les packages
pip install streamlit torch torchvision opencv-python Pillow numpy matplotlib pandas
```

### Étape 2 : Télécharger les modèles

#### GroundingDINO (1.7 GB)
```
URL: https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
Destination: checkpoints/groundingdino_swint_ogc.pth
```

#### SAM (2.4 GB)
```
URL: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
Destination: checkpoints/sam_vit_h_4b8939.pth
```

### Étape 3 : Cloner GroundingDINO

```powershell
git clone https://github.com/IDEA-Research/GroundingDINO.git
```

### Étape 4 : Lancer l'application

```powershell
# Script de lancement automatique
.\run.ps1
```

Ou manuellement :
```powershell
streamlit run app_with_models.py
```

---

## 📁 Structure des Fichiers

```
projet jeff/
├── app.py                          # ⭐ Version démo (sans modèles)
├── app_with_models.py              # Version complète avec modèles
├── requirements.txt                # Dépendances Python
├── README.md                       # Documentation détaillée
├── QUICK_START.md                  # Ce fichier
├── install.ps1                     # Script d'installation
├── run.ps1                         # Script de lancement
├── moyens de transport.ipynb       # Notebook original
├── checkpoints/                    # 📦 Modèles (à créer)
│   ├── groundingdino_swint_ogc.pth
│   └── sam_vit_h_4b8939.pth
└── GroundingDINO/                  # Repository cloné
```

---

## 🎮 Utilisation de l'Application

### 1. Détection Simple
- Uploadez une image
- Choisissez une catégorie ou créez un prompt personnalisé
- Ajustez les seuils si nécessaire
- Cliquez sur "Lancer la détection"

### 2. Traitement Batch
- Uploadez plusieurs images
- Les mêmes paramètres s'appliquent à toutes
- Téléchargez le rapport JSON

### 3. Personnaliser les Prompts
Exemples de prompts :
```
Défauts : crash. broken. damaged. dent
Pièces : wheel. door. mirror. bumper
Qualité : scratch. gap. misalignment
```

---

## 🎯 Catégories Pré-configurées

| Catégorie | Prompts |
|-----------|---------|
| 🔴 Défauts | crash, collision, crushed, broken, smashed |
| 🔧 Pièces | tire, wheel, door, hood, bumper, mirror |
| ✨ Qualité | weld, seam, gap, misalignment |
| 🪑 Intérieur | seat, dashboard, steering wheel |
| ⚙️ Moteur | engine, battery, radiator, filter |
| 🎨 Peinture | scratch, chip, bubble, orange peel |

---

## 💡 Conseils pour la Démo

### Pour impressionner :
1. **Commencez par la version démo** (app.py) pour montrer l'interface
2. **Expliquez l'architecture** : GroundingDINO + SAM
3. **Montrez la flexibilité** : changez les prompts en direct
4. **Utilisez des images variées** : voitures, pièces, défauts

### Points clés à mentionner :
- ✅ Zero-shot learning (pas de réentraînement)
- ✅ Prompts textuels flexibles
- ✅ Segmentation au pixel près
- ✅ Traitement batch pour production

### Limitations à connaître :
- ⏱️ ~2-3 secondes par image (GPU)
- 🔍 Précision sur défauts subtils
- 💻 Nécessite GPU pour performances optimales

---

## 🐛 Dépannage

### L'application ne démarre pas
```powershell
# Vérifier Python
python --version

# Réinstaller Streamlit
pip install --upgrade streamlit

# Lancer avec logs
streamlit run app.py --logger.level=debug
```

### Erreur "Module not found"
```powershell
# Réinstaller les dépendances
pip install -r requirements.txt
```

### GPU non détecté
```powershell
# Vérifier CUDA
python -c "import torch; print(torch.cuda.is_available())"
```
L'application fonctionnera en mode CPU (plus lent).

### Modèles non chargés (version complète)
1. Vérifiez que les fichiers sont dans `checkpoints/`
2. Vérifiez les noms des fichiers (sensible à la casse)
3. Vérifiez que GroundingDINO est cloné

---

## 🚀 Commandes Rapides

```powershell
# Installation rapide
.\install.ps1

# Lancement rapide
.\run.ps1

# Version démo seulement
streamlit run app.py

# Version complète seulement
streamlit run app_with_models.py

# Arrêter l'application
Ctrl + C
```

---

## 📊 Configuration Système Recommandée

### Minimum (Version Démo)
- Python 3.8+
- 4 GB RAM
- Pas de GPU nécessaire

### Recommandé (Version Complète)
- Python 3.8+
- 16 GB RAM
- NVIDIA GPU avec 8GB+ VRAM
- CUDA 11.8+

### Optimal
- Python 3.10+
- 32 GB RAM
- NVIDIA RTX 3090 ou supérieur
- CUDA 11.8+
- SSD pour stockage

---

## 🎓 Pour la Présentation

### Timeline suggérée (10 min)

1. **Introduction (1 min)**
   - Contexte : Inspection automobile
   - Objectif : Automatisation avec IA

2. **Démonstration Interface (3 min)**
   - Upload d'image
   - Sélection de catégorie
   - Ajustement des paramètres
   - Résultat avec visualisation

3. **Architecture Technique (3 min)**
   - GroundingDINO : Détection
   - SAM : Segmentation
   - Zero-shot learning

4. **Fonctionnalités Avancées (2 min)**
   - Traitement batch
   - Prompts personnalisés
   - Export des résultats

5. **Q&A (1 min)**

---

## 📞 Support

Pour toute question :
1. Consultez `README.md` pour la documentation complète
2. Vérifiez les issues GitHub des projets
3. Testez d'abord avec la version démo

---

**Bonne démonstration ! 🎉**
