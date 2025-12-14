# 🎯 Bibliothèque de Prompts pour Grounded-SAM

## 📋 Guide de Création de Prompts

### Structure d'un Prompt
```
objet1. objet2. objet3. ...
```
- Séparer par des **points** (.)
- Utiliser des noms simples et clairs en **anglais**
- Être spécifique mais pas trop technique
- Éviter les phrases complètes

### ✅ Bons Exemples
```
wheel. tire. door. bumper
damaged bumper. broken headlight. scratched paint
```

### ❌ Mauvais Exemples
```
the wheel of the car        # Trop de mots
roue. porte                 # Pas en anglais
object. thing               # Trop vague
```

---

## 🚗 Prompts par Catégorie

### 🔴 Accidents et Dommages

#### Dommages Majeurs
```
crash. collision. crushed car. smashed. major damage. wreck. totaled vehicle
```

#### Dommages Modérés
```
dent. bent metal. damaged bumper. cracked windshield. broken headlight
```

#### Dommages Légers
```
scratch. minor dent. paint chip. small crack. surface damage
```

#### Zones Spécifiques
```
damaged hood. crushed door. broken mirror. cracked bumper. shattered glass
```

---

### 🔧 Pièces et Composants

#### Extérieur Avant
```
front bumper. headlight. grille. hood. windshield. front wheel. license plate
```

#### Extérieur Arrière
```
rear bumper. taillight. trunk. rear windshield. exhaust pipe. rear wheel
```

#### Côtés
```
door. side mirror. window. wheel. tire. fender. side panel. running board
```

#### Éclairage
```
headlight. taillight. turn signal. fog light. brake light. license plate light
```

#### Roues et Pneus
```
wheel. tire. rim. hubcap. brake disc. wheel well. lug nut
```

---

### ✨ Inspection Qualité

#### Défauts de Carrosserie
```
body gap. panel gap. misalignment. uneven surface. body wave. panel fit
```

#### Défauts de Soudure
```
weld. weld bead. weld spatter. incomplete weld. weld crack. weld porosity
```

#### Défauts d'Assemblage
```
loose part. missing fastener. improper fit. assembly gap. mounting error
```

---

### 🎨 Défauts de Peinture

#### Défauts de Surface
```
paint scratch. paint chip. paint bubble. paint blister. paint crack
```

#### Défauts de Texture
```
orange peel. rough surface. uneven texture. paint run. paint sag
```

#### Défauts de Couleur
```
color mismatch. faded paint. discoloration. color variation. paint fade
```

#### Contamination
```
paint contamination. dust nibs. dirt in paint. paint inclusion. foreign material
```

---

### 🪑 Intérieur

#### Tableau de Bord
```
dashboard. instrument cluster. center console. infotainment screen. air vent. glove box
```

#### Sièges
```
front seat. rear seat. headrest. seat belt. seat cushion. seat back
```

#### Volant et Commandes
```
steering wheel. gear shifter. pedals. turn signal lever. wiper control
```

#### Portes et Vitres
```
door panel. window. door handle. power window switch. door lock. armrest
```

---

### ⚙️ Compartiment Moteur

#### Composants Majeurs
```
engine. battery. radiator. air filter. alternator. starter motor
```

#### Fluides et Réservoirs
```
coolant reservoir. brake fluid reservoir. power steering reservoir. oil cap. windshield washer reservoir
```

#### Courroies et Tuyaux
```
drive belt. timing belt. coolant hose. fuel line. vacuum hose. air intake hose
```

---

## 🎓 Prompts Avancés

### Détection Multi-Niveaux

#### Niveau 1 : Global
```
car. vehicle. automobile
```

#### Niveau 2 : Parties Principales
```
front. rear. side. roof. underbody
```

#### Niveau 3 : Composants Détaillés
```
front bumper. headlight assembly. grille. hood latch. fog light bezel
```

---

### Prompts Contextuels

#### Environnement de Production
```
assembly line. production station. quality checkpoint. inspection area. paint booth
```

#### Outils et Équipements
```
tool. fixture. jig. clamp. measuring device. inspection gauge
```

#### Personnel et Sécurité
```
worker. operator. safety vest. helmet. gloves. safety glasses
```

---

## 💡 Prompts Personnalisés par Scénario

### Scénario 1 : Évaluation d'Accident d'Assurance
```
Prompt recommandé:
damaged part. crushed panel. broken glass. bent frame. deployed airbag

Seuils suggérés:
- Box threshold: 0.25
- Text threshold: 0.20
```

### Scénario 2 : Inspection Pré-livraison
```
Prompt recommandé:
paint defect. panel gap. misalignment. scratch. contamination

Seuils suggérés:
- Box threshold: 0.30
- Text threshold: 0.25
```

### Scénario 3 : Inventaire de Pièces
```
Prompt recommandé:
wheel. door. hood. bumper. mirror. headlight. taillight

Seuils suggérés:
- Box threshold: 0.35
- Text threshold: 0.30
```

### Scénario 4 : Contrôle Qualité Peinture
```
Prompt recommandé:
orange peel. paint run. color mismatch. dirt nib. paint bubble

Seuils suggérés:
- Box threshold: 0.20
- Text threshold: 0.15
```

---

## 🔧 Optimisation des Prompts

### Trop de Détections (Faux Positifs)
**Solution :**
1. Augmenter box_threshold (0.30 → 0.35)
2. Augmenter text_threshold (0.20 → 0.25)
3. Utiliser des prompts plus spécifiques

### Pas Assez de Détections (Faux Négatifs)
**Solution :**
1. Diminuer box_threshold (0.25 → 0.20)
2. Diminuer text_threshold (0.20 → 0.15)
3. Utiliser des synonymes ou termes alternatifs

### Détections Incorrectes
**Solution :**
1. Raffiner le vocabulaire du prompt
2. Ajouter des termes qualificatifs
3. Tester différentes formulations

---

## 📚 Vocabulaire Automobile Utile

### Termes Généraux
- vehicle, automobile, car
- body, chassis, frame
- panel, part, component
- surface, finish, coating

### Matériaux
- metal, steel, aluminum
- plastic, composite, fiber
- glass, rubber, foam

### Conditions
- new, used, worn
- damaged, broken, cracked
- scratched, dented, bent
- rusty, corroded, oxidized

### Couleurs
- paint, coating, finish
- color, shade, tone
- metallic, matte, glossy

---

## 🎯 Prompts Prêts à l'Emploi

### Copier-Coller Direct

#### Inspection Rapide Complète
```
wheel. door. hood. bumper. mirror. headlight. windshield. roof. trunk
```

#### Détection de Dommages Complète
```
crash. dent. scratch. crack. broken glass. damaged panel. bent metal
```

#### Contrôle Qualité Carrosserie
```
panel gap. misalignment. weld defect. surface irregularity. paint defect
```

#### Inspection Sécurité
```
tire. brake. headlight. taillight. mirror. windshield. seat belt
```

---

## 🧪 Prompts Expérimentaux

### Pour Tester les Limites

#### Très Spécifique
```
driver side front wheel. passenger side headlight. rear left taillight
```

#### Très Général
```
car part. vehicle component. automotive element
```

#### Avec Qualificatifs
```
damaged front bumper. cracked rear windshield. scratched left door
```

---

## 📊 Matrice de Décision

| Objectif | Prompts | Box Threshold | Text Threshold |
|----------|---------|---------------|----------------|
| Détection large | Généraux | 0.20 | 0.15 |
| Détection normale | Spécifiques | 0.25 | 0.20 |
| Détection précise | Très spécifiques | 0.30 | 0.25 |
| Inspection stricte | Qualificatifs + | 0.35 | 0.30 |

---

## 💭 Notes Importantes

### À Retenir
- ✅ L'anglais fonctionne mieux que les autres langues
- ✅ Les noms simples sont plus efficaces que les descriptions
- ✅ La séparation par points est cruciale
- ✅ Tester et ajuster est normal

### Limitations
- ❌ Pas de détection de texte sur les panneaux
- ❌ Difficultés avec les objets très petits
- ❌ Peut confondre des objets similaires
- ❌ Sensible à l'éclairage et à l'angle

---

**Astuce Pro** : Créez votre propre bibliothèque de prompts testés et validés pour vos cas d'usage spécifiques !
