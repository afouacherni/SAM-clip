# 🚗 Grounded-SAM Automotive Inspector

Interface Streamlit interactive pour la détection et segmentation d'objets dans le secteur automobile utilisant Grounded-SAM.

## 📋 Description

Cette application web permet de :
- ✅ Détecter des objets automobiles par prompts textuels
- ✅ Segmenter précisément les instances détectées
- ✅ Traiter plusieurs images en batch
- ✅ Visualiser des statistiques détaillées
- ✅ Exporter les résultats

## 🚀 Installation

### Prérequis
- Python 3.8 ou supérieur
- GPU NVIDIA avec CUDA (recommandé) ou CPU
- 8 GB de RAM minimum

### Étapes d'installation

1. **Cloner ou télécharger le projet**
```bash
cd "c:\Users\user\Desktop\projet jeff"
```

2. **Créer un environnement virtuel (recommandé)**
```bash
python -m venv venv
.\venv\Scripts\activate
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

4. **Télécharger les modèles pré-entraînés**

Créez un dossier `checkpoints` et téléchargez les modèles :

```bash
mkdir checkpoints
cd checkpoints
```

- **GroundingDINO**: [groundingdino_swint_ogc.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth)
- **SAM**: [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)

5. **Cloner les repositories nécessaires**

```bash
cd ..
git clone https://github.com/IDEA-Research/GroundingDINO.git
```

## 🎮 Utilisation

### Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvrira automatiquement dans votre navigateur par défaut à l'adresse : `http://localhost:8501`

### Fonctionnalités

#### 📸 Détection Simple
1. Uploadez une image (PNG, JPG, JPEG)
2. Choisissez une catégorie de détection ou personnalisez votre prompt
3. Ajustez les seuils de détection
4. Cliquez sur "Lancer la détection"
5. Visualisez les résultats et téléchargez-les

#### 📁 Traitement Batch
1. Uploadez plusieurs images simultanément
2. Lancez le traitement en masse
3. Consultez le rapport récapitulatif
4. Exportez les résultats en JSON

#### 📊 Statistiques
- Visualisez la distribution des classes détectées
- Analysez les scores de confiance
- Consultez les métriques globales

## 🎯 Catégories de prompts disponibles

- 🔴 **Défauts (Accidents)**: Détection de dommages, collisions, impacts
- 🔧 **Pièces**: Identification de composants (roues, portes, pare-chocs, etc.)
- ✨ **Qualité**: Détection de défauts de fabrication (soudures, espaces, etc.)
- 🪑 **Intérieur**: Analyse des composants intérieurs
- ⚙️ **Moteur**: Inspection des pièces mécaniques
- 🎨 **Défauts Peinture**: Détection d'imperfections de peinture

## 🛠️ Configuration

### Paramètres ajustables dans la sidebar :

- **Seuil de boîte englobante** (0.1 - 0.5): Confiance minimale pour accepter une détection
- **Seuil de texte** (0.1 - 0.5): Similarité minimale entre le prompt et l'objet détecté

### Prompts personnalisés

Vous pouvez créer vos propres prompts en listant les objets à détecter séparés par des points :
```
wheel. door. bumper. headlight. mirror
```

## 📁 Structure du projet

```
projet jeff/
├── app.py                          # Application Streamlit principale
├── requirements.txt                # Dépendances Python
├── README.md                       # Ce fichier
├── moyens de transport.ipynb       # Notebook Jupyter original
├── checkpoints/                    # Modèles pré-entraînés (à créer)
│   ├── groundingdino_swint_ogc.pth
│   └── sam_vit_h_4b8939.pth
└── GroundingDINO/                  # Repository cloné
```

## 🏗️ Architecture technique

### Modèles utilisés

1. **GroundingDINO**
   - Détection d'objets zero-shot
   - Basé sur des prompts textuels
   - Pas besoin de réentraînement

2. **Segment Anything Model (SAM)**
   - Segmentation d'instance de haute qualité
   - Segmentation au niveau pixel
   - Modèle universel

### Pipeline de traitement

```
Image → GroundingDINO → Boîtes englobantes → SAM → Masques de segmentation → Visualisation
```

## 💡 Cas d'usage pour l'automobile

### Inspection qualité
- Détection de défauts de fabrication
- Vérification de l'alignement des pièces
- Contrôle des soudures et joints

### Analyse de dommages
- Évaluation automatique des accidents
- Détection de pièces endommagées
- Estimation des réparations

### Contrôle de production
- Vérification de la présence des composants
- Inspection de la peinture
- Contrôle dimensionnel

## 🔧 Dépannage

### Erreur CUDA / GPU non détecté
```bash
# Vérifier CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

Si GPU non disponible, l'application fonctionnera en mode CPU (plus lent).

### Erreur de mémoire
- Réduire la résolution des images
- Traiter moins d'images en batch
- Fermer d'autres applications

### Modèles non trouvés
Vérifiez que les fichiers sont bien dans le dossier `checkpoints/` :
```bash
dir checkpoints
```

## 📊 Performance

- **Avec GPU (CUDA)**: ~2-3 secondes par image
- **Avec CPU**: ~10-15 secondes par image
- **Mémoire requise**: 4-8 GB VRAM (GPU) ou 8-16 GB RAM (CPU)

## 🚀 Améliorations futures

- [ ] Intégration avec bases de données
- [ ] API REST pour intégration dans d'autres systèmes
- [ ] Fine-tuning sur données spécifiques
- [ ] Optimisation TensorRT
- [ ] Support vidéo en temps réel
- [ ] Export vers différents formats (COCO, YOLO, etc.)

## 📝 Notes pour la démonstration

### Points clés à mentionner :
- **Zero-shot learning**: Pas besoin de données d'entraînement
- **Flexibilité**: Modification des prompts en temps réel
- **Scalabilité**: Traitement batch pour production
- **Précision**: Segmentation au niveau pixel

### Limitations actuelles :
- Vitesse de traitement (~3s/image)
- Précision sur défauts très subtils
- Besoin d'un GPU pour performances optimales

## 📚 Ressources

- [GroundingDINO GitHub](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Streamlit Documentation](https://docs.streamlit.io)

## 👤 Auteur

Développé pour démonstration technique - Décembre 2024

## 📄 Licence

Ce projet est développé à des fins de démonstration technique.

---

**Bonne démonstration ! 🚀**
