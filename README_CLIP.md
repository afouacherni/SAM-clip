# 🔍 CLIP Plastic Detector - Guide de Démarrage Rapide

## 📋 Description

Application de détection et segmentation d'objets plastiques transparents utilisant **CLIP** (pour la détection) et **SAM** (pour la segmentation).

### Classes Détectées

1. 🍾 **Bottle PET Transparent** - Bouteilles en plastique transparent
2. 📦 **Film Plastic Food Transparent** - Films plastiques alimentaires transparents
3. 🍱 **Tray Plastic Transparent** - Barquettes en plastique transparent

## 🎯 Architecture

- **CLIP (ViT-B/32)** : Détection zero-shot avec descriptions textuelles
- **SAM (Segment Anything)** : Segmentation précise au pixel près
- **Streamlit** : Interface web interactive

## 🚀 Installation

### 1. Prérequis

- Python 3.8 ou supérieur
- CUDA (optionnel, pour GPU)
- Git

### 2. Installer les dépendances

```powershell
.\install_clip.ps1
```

Ce script va :
- Créer un environnement virtuel Python
- Installer toutes les dépendances
- Vérifier la présence des modèles

### 3. Télécharger le modèle SAM

Téléchargez le checkpoint SAM :
- **Lien** : https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
- **Emplacement** : `checkpoints/sam_vit_h_4b8939.pth`

```powershell
# Créer le dossier checkpoints
mkdir checkpoints

# Télécharger SAM (via PowerShell)
Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -OutFile "checkpoints\sam_vit_h_4b8939.pth"
```

**Note** : CLIP se téléchargera automatiquement au premier lancement.

## ▶️ Lancement

```powershell
.\run_clip.ps1
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse :
```
http://localhost:8501
```

## 📖 Utilisation

### Mode Détection Simple

1. Allez dans l'onglet **"📸 Single Detection"**
2. Uploadez une image (PNG, JPG, JPEG)
3. Ajustez le seuil de détection si nécessaire (sidebar)
4. Cliquez sur **"🔍 Run Detection"**
5. Visualisez les résultats :
   - **CLIP** : Boîtes de détection avec labels
   - **SAM** : Masques de segmentation colorés
   - **Combined** : Détection + Segmentation

### Mode Batch

1. Allez dans l'onglet **"📁 Batch Processing"**
2. Uploadez plusieurs images
3. Cliquez sur **"🚀 Process All Images"**
4. Visualisez les statistiques de détection

### Paramètres

**Detection Threshold** (Seuil de détection) :
- Valeur basse (0.05-0.10) : Plus de détections, plus de faux positifs
- Valeur haute (0.20-0.50) : Moins de détections, plus précis
- Recommandé : **0.15**

## 📊 Résultats

L'application génère 3 types de visualisations :

1. **CLIP Detection** : Boîtes englobantes avec classes et scores de confiance
2. **SAM Segmentation** : Masques de segmentation précis avec couleurs
3. **Combined Result** : Fusion détection + segmentation

Vous pouvez télécharger chaque résultat individuellement.

## 🔧 Différences avec GroundingDINO

| Caractéristique | GroundingDINO | CLIP + SAM |
|----------------|---------------|------------|
| **Type de détection** | Open-vocabulary detection | Zero-shot classification |
| **Entrée** | Prompts textuels libres | Propositions de régions + classification |
| **Vitesse** | Rapide | Moyen (génération de propositions) |
| **Précision** | Très bonne sur objets variés | Excellente sur classes spécifiques |
| **Flexibilité** | Très flexible | Nécessite propositions de régions |

## 🎨 Format des Résultats

### Image de l'attachement

L'image que vous avez fournie montre le format de sortie attendu :
- Boîtes de détection colorées (rose/magenta)
- Labels avec noms de classes
- Masques de segmentation transparents
- Zoom sur détails

## 💡 Conseils

### Pour améliorer la détection :

1. **Ajuster le seuil** : Commencez à 0.15, augmentez si trop de faux positifs
2. **Images de qualité** : Utilisez des images nettes et bien éclairées
3. **Objets visibles** : Les objets doivent être clairement visibles
4. **Fond contrasté** : Un fond contrasté améliore la détection

### Pour les objets transparents :

- Assurez-vous qu'il y a un bon contraste avec l'arrière-plan
- L'éclairage doit révéler les contours
- Évitez les reflets trop intenses

## 🐛 Dépannage

### Erreur : "Models not loaded"
- Vérifiez que `checkpoints/sam_vit_h_4b8939.pth` existe
- Relancez l'application

### Erreur : "CUDA out of memory"
- L'application basculera automatiquement sur CPU
- Réduisez la taille des images

### Pas de détections
- Baissez le seuil de détection (0.10)
- Vérifiez que les objets correspondent aux 3 classes
- Testez avec une autre image

### CLIP téléchargement lent
- Au premier lancement, CLIP télécharge ~350 MB
- Attendez la fin du téléchargement

## 📦 Structure des Fichiers

```
projet jeff - Copie/
├── app_clip_detector.py      # Application principale avec CLIP
├── requirements_clip.txt      # Dépendances Python
├── install_clip.ps1          # Script d'installation
├── run_clip.ps1              # Script de lancement
├── README_CLIP.md            # Ce fichier
├── checkpoints/
│   └── sam_vit_h_4b8939.pth  # Modèle SAM (à télécharger)
└── venv_clip/                # Environnement virtuel (créé par install)
```

## 🔬 Pipeline Technique

1. **Génération de propositions** : Sliding window multi-échelle sur l'image
2. **Classification CLIP** : Chaque région est classifiée avec CLIP
3. **NMS** : Suppression des détections dupliquées
4. **Segmentation SAM** : Génération de masques précis pour chaque détection
5. **Post-traitement** : Nettoyage morphologique des masques
6. **Visualisation** : Affichage avec couleurs et labels

## 📚 Ressources

- **CLIP** : https://github.com/openai/CLIP
- **SAM** : https://github.com/facebookresearch/segment-anything
- **Streamlit** : https://streamlit.io/

## 🆚 Comparaison avec l'ancien système

### Ancien (GroundingDINO)
```python
# Détection directe avec prompt textuel
prompt = "burnt body panel. deformed bumper. broken lights"
boxes, logits, phrases = predict(model, image, prompt)
```

### Nouveau (CLIP)
```python
# Classification des régions proposées
classes = ["bottle pet transparent", "film plastic food transparent", "tray plastic transparent"]
for region in proposals:
    score, class_idx = clip_classify(region, classes)
```

## ✅ Avantages de CLIP

- ✅ Pas besoin du repository GroundingDINO
- ✅ CLIP se télécharge automatiquement
- ✅ Classification plus précise pour classes spécifiques
- ✅ Meilleure compréhension du langage naturel
- ✅ Installation plus simple

## ⚠️ Limitations

- ⚠️ Plus lent que GroundingDINO (génération de propositions)
- ⚠️ Nécessite des seuils bien ajustés
- ⚠️ Mieux pour un nombre limité de classes

## 🎯 Prochaines Étapes

1. Testez avec vos images
2. Ajustez les seuils selon vos besoins
3. Ajoutez d'autres classes si nécessaire (modifier `PLASTIC_CLASSES` dans le code)

## 📞 Support

Pour toute question ou problème, vérifiez :
1. Que Python est bien installé
2. Que SAM checkpoint est téléchargé
3. Que l'environnement virtuel est activé
4. Les logs dans le terminal

---

**Bon détection ! 🔍♻️**
