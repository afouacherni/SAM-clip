# 🖼️ Guide des Images de Test

## 📁 Sources d'Images Recommandées

### 1. Images d'Accidents de Voiture
- **Unsplash** : https://unsplash.com/s/photos/car-accident
- **Pexels** : https://www.pexels.com/search/car%20damage/
- **Pixabay** : https://pixabay.com/images/search/car%20crash/

### 2. Pièces Automobiles
- **Unsplash** : https://unsplash.com/s/photos/car-parts
- **Pexels** : https://www.pexels.com/search/car%20parts/

### 3. Véhicules en Production
- **Unsplash** : https://unsplash.com/s/photos/car-factory
- **Pexels** : https://www.pexels.com/search/automobile%20factory/

## 🎯 Scénarios de Test Recommandés

### Scénario 1 : Détection de Dommages
**Prompt** : `crash. collision. broken. damaged. dent`
**Images** : Voitures accidentées avec dégâts visibles
**Résultat attendu** : Détection des zones endommagées

### Scénario 2 : Identification de Pièces
**Prompt** : `wheel. door. hood. bumper. mirror. headlight`
**Images** : Vue complète d'un véhicule
**Résultat attendu** : Identification et segmentation de chaque pièce

### Scénario 3 : Inspection Qualité
**Prompt** : `scratch. gap. misalignment. paint defect`
**Images** : Gros plans de surfaces de véhicules
**Résultat attendu** : Détection des défauts de surface

### Scénario 4 : Intérieur Automobile
**Prompt** : `seat. dashboard. steering wheel. console`
**Images** : Intérieur de véhicule
**Résultat attendu** : Segmentation des composants intérieurs

## 📸 Conseils pour de Bonnes Images de Test

### ✅ Images Idéales
- Résolution moyenne à haute (1024x768 minimum)
- Éclairage uniforme
- Objets clairement visibles
- Fond pas trop chargé
- Format JPG ou PNG

### ❌ À Éviter
- Images trop sombres ou surexposées
- Trop basse résolution (<640x480)
- Objets trop petits dans l'image
- Trop d'éléments différents

## 🎨 Suggestions d'Images par Catégorie

### 🔴 Défauts (Accidents)
```
Exemples :
- Pare-choc avant cassé
- Porte enfoncée
- Capot bosselé
- Phare brisé
- Rétroviseur arraché
```

### 🔧 Pièces
```
Exemples :
- Vue de côté complète d'une voiture
- Vue de face avec phares visibles
- Vue arrière avec feux
- Roue et pneu en gros plan
```

### 🎨 Défauts Peinture
```
Exemples :
- Rayure sur carrosserie
- Peinture écaillée
- Rouille
- Décoloration
```

### 🪑 Intérieur
```
Exemples :
- Tableau de bord complet
- Sièges avant
- Console centrale
- Volant
```

## 🚀 Dataset de Démonstration

### Option 1 : Dataset Public
**COCO Dataset** (images générales avec voitures)
- URL : https://cocodataset.org/
- Téléchargement : Sélectionner uniquement catégorie "car"

### Option 2 : Créer votre Dataset
1. Télécharger 10-20 images variées
2. Organiser par catégorie
3. Renommer clairement (ex: `accident_01.jpg`, `wheel_close_01.jpg`)

### Structure Suggérée
```
test_images/
├── accidents/
│   ├── accident_01.jpg
│   ├── accident_02.jpg
│   └── ...
├── parts/
│   ├── wheel_01.jpg
│   ├── door_01.jpg
│   └── ...
├── quality/
│   ├── scratch_01.jpg
│   └── ...
└── interior/
    ├── dashboard_01.jpg
    └── ...
```

## 🎓 Pour la Présentation

### Images Essentielles (Minimum 5)
1. **Voiture complète** (vue de côté) → Détection de pièces
2. **Accident/Dommage** → Détection de défauts
3. **Roue en gros plan** → Précision de segmentation
4. **Intérieur** → Versatilité du modèle
5. **Peinture rayée** → Détection de défauts subtils

### Timeline de Démo (par image)
1. Upload (5s)
2. Sélection du prompt (5s)
3. Détection (2-3s avec GPU)
4. Analyse des résultats (10s)
5. Ajustement des paramètres si nécessaire (10s)

**Total par image** : ~30-40 secondes

## 💡 Astuces

### Pour des Résultats Impressionnants
- Commencez avec une image simple (peu d'objets)
- Utilisez des prompts spécifiques
- Ajustez les seuils si trop ou trop peu de détections
- Montrez la segmentation précise (zoom sur les masques)

### Pour Montrer la Flexibilité
- Utilisez la même image avec différents prompts
- Montrez comment changer le prompt capture différents objets
- Démontrez le mode batch avec plusieurs images similaires

### Erreurs à Éviter en Démo
- ❌ Images trop complexes au début
- ❌ Prompts trop génériques ("object")
- ❌ Seuils trop bas (trop de faux positifs)
- ❌ Images trop volumineuses (long chargement)

## 📥 Téléchargement Rapide

### Commandes PowerShell pour Télécharger des Images de Test
```powershell
# Créer le dossier
New-Item -ItemType Directory -Path "test_images" -Force

# Note : Téléchargez manuellement depuis Unsplash/Pexels
# ou utilisez leur API avec une clé
```

### Sites avec Images Libres de Droits
1. **Unsplash** - Haute qualité, licence libre
2. **Pexels** - Grande variété, gratuit
3. **Pixabay** - Nombreuses options, gratuit
4. **Wikimedia Commons** - Images encyclopédiques

## ✅ Checklist Avant la Démo

- [ ] 5-10 images variées téléchargées
- [ ] Images testées individuellement
- [ ] Prompts optimisés pour chaque image
- [ ] Scénarios de démo préparés
- [ ] Sauvegarde locale des images
- [ ] Connexion internet stable (si chargement en ligne)

---

**Astuce finale** : Préparez quelques images "de secours" au cas où certaines ne donneraient pas de bons résultats en direct !
