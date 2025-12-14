# \u267b\ufe0f Guide Rapide - D\u00e9tecteur de Plastiques Transparents

## \ud83c\udfaf Classes D\u00e9tect\u00e9es

1. **\ud83c\udf7e Bottle PET Transparent** - Bouteilles en plastique PET transparent
2. **\ud83d\udce6 Film Plastic Food Transparent** - Films plastiques alimentaires transparents  
3. **\ud83c\udf71 Tray Plastic Transparent** - Barquettes/plateaux en plastique transparent

## \ud83d\ude80 Lancement Rapide

```powershell
# Lancer l'application
.\run.ps1

# Ou directement
streamlit run app_with_models.py
```

L'application s'ouvre automatiquement dans votre navigateur.

## \u2699\ufe0f Param\u00e8tres Optimaux

### Seuils Recommand\u00e9s
- **Box Threshold**: 0.22 (ajuster entre 0.18-0.30)
- **Text Threshold**: 0.22 (ajuster entre 0.18-0.30)
- **Image Enhancement**: \u2705 ACTIV\u00c9 (fortement recommand\u00e9)

### Cat\u00e9gories de D\u00e9tection
- **\u267b\ufe0f All Plastic Items**: D\u00e9tecte tous les types (RECOMMAND\u00c9)
- **\ud83c\udf7e Bottles Only**: Uniquement les bouteilles
- **\ud83d\udce6 Films Only**: Uniquement les films
- **\ud83c\udf71 Trays Only**: Uniquement les barquettes

## \ud83d\udcf8 Conseils pour de Meilleurs R\u00e9sultats

### Qualit\u00e9 d'Image
\u2705 **BON**:
- \u00c9clairage uniforme et lumineux
- Fond contrast\u00e9 (sombre de pr\u00e9f\u00e9rence)
- Objets bien visibles et d\u00e9gag\u00e9s
- Image nette et claire

\u274c **\u00c0 \u00c9VITER**:
- Reflets intenses ou \u00e9blouissements
- Arri\u00e8re-plan encombr\u00e9
- Image floue ou sous-expos\u00e9e
- Objets trop empil\u00e9s

### Am\u00e9lioration Automatique

L'application applique automatiquement (si activ\u00e9):
1. **D\u00e9bruitage** - R\u00e9duction du bruit
2. **CLAHE** - Am\u00e9lioration du contraste adaptatif
3. **Sharpening** - Nettet\u00e9 des contours
4. **Brightness/Contrast** - Optimisation de la luminosit\u00e9

## \ud83c\udfa8 Codes Couleur

Les r\u00e9sultats utilisent des couleurs sp\u00e9cifiques:
- **\ud83d\udc96 Rose/Magenta** = Bouteilles (bottle)
- **\ud83d\udc99 Cyan/Bleu** = Films (film)
- **\ud83e\udde1 Orange** = Barquettes (tray)

## \ud83d\udcca R\u00e9sultats Affich\u00e9s

### 3 Types de Visualisation

1. **\ud83c\udfaf GroundingDINO**
   - Bo\u00eetes de d\u00e9tection
   - Labels avec classes
   - Scores de confiance

2. **\u2702\ufe0f SAM Segmentation**
   - Masques de segmentation
   - Couleurs par type
   - Pr\u00e9cision au pixel

3. **\ud83d\udd17 Combined**
   - Fusion compl\u00e8te
   - D\u00e9tection + Segmentation

## \ud83d\udd27 Ajustement des Seuils

### Si trop de faux positifs:
\u2b06\ufe0f **Augmenter** les seuils \u00e0 0.28-0.30

### Si objets non d\u00e9tect\u00e9s:
\u2b07\ufe0f **Diminuer** les seuils \u00e0 0.18-0.20

### Pour objets tr\u00e8s transparents:
- Activer l'am\u00e9lioration d'image
- Utiliser des seuils plus bas (0.18)
- V\u00e9rifier l'\u00e9clairage de l'image source

## \ud83d\udcdd Exemple de Prompts

### Prompt par D\u00e9faut (Optimis\u00e9)
```
transparent plastic bottle . transparent PET bottle . clear plastic bottle . 
transparent food film . transparent plastic wrap . clear plastic film . 
transparent plastic tray . clear plastic tray . food plastic tray
```

### Personnalisation
Vous pouvez \u00e9diter le prompt pour:
- Ajouter des variantes: "empty bottle", "water bottle"
- Sp\u00e9cifier des caract\u00e9ristiques: "crushed bottle", "folded film"
- Cibler des formes: "round tray", "rectangular tray"

## \ud83d\udcbe Exportation

Chaque r\u00e9sultat peut \u00eatre t\u00e9l\u00e9charg\u00e9 s\u00e9par\u00e9ment:
- **\u2b07\ufe0f GroundingDINO** - Bo\u00eetes de d\u00e9tection
- **\u2b07\ufe0f SAM** - Masques de segmentation
- **\u2b07\ufe0f Combined** - R\u00e9sultat complet

## \ud83d\udcc1 Traitement Par Lots

1. Aller dans l'onglet **"\ud83d\udcc1 Batch Processing"**
2. Upload plusieurs images
3. Cliquer sur **"\ud83d\ude80 Process All Images"**
4. Visualiser les statistiques pour chaque image

## \ud83d\udc1b D\u00e9pannage

### Aucune D\u00e9tection
- \u2714\ufe0f V\u00e9rifier que les objets correspondent aux 3 classes
- \u2714\ufe0f Baisser les seuils \u00e0 0.18
- \u2714\ufe0f Activer l'am\u00e9lioration d'image
- \u2714\ufe0f Tester avec une image de meilleure qualit\u00e9

### Trop de Faux Positifs
- \u2714\ufe0f Augmenter les seuils \u00e0 0.28-0.30
- \u2714\ufe0f Utiliser une cat\u00e9gorie sp\u00e9cifique (Bottles/Films/Trays)
- \u2714\ufe0f V\u00e9rifier le prompt personnalis\u00e9

### Performance Lente
- \u2714\ufe0f R\u00e9duire la taille des images
- \u2714\ufe0f V\u00e9rifier si GPU est utilis\u00e9 (icone dans sidebar)
- \u2714\ufe0f Traiter moins d'images en batch

### Erreur de Mod\u00e8le
- \u2714\ufe0f V\u00e9rifier `checkpoints/groundingdino_swint_ogc.pth`
- \u2714\ufe0f V\u00e9rifier `checkpoints/sam_vit_h_4b8939.pth`
- \u2714\ufe0f V\u00e9rifier que `GroundingDINO/` existe

## \ud83d\udcca Exemples de R\u00e9sultats

Selon votre image de r\u00e9f\u00e9rence, l'application g\u00e9n\u00e8re:

**Image d'Origine** \u2192 **R\u00e9sultat Segment\u00e9 & Classifi\u00e9**

- Bo\u00eetes color\u00e9es avec labels
- Masques de segmentation pr\u00e9cis
- Identification de chaque objet avec sa classe
- Scores de confiance affich\u00e9s

## \u2728 Fonctionnalit\u00e9s Avanc\u00e9es

### Am\u00e9lioration d'Image
L'option "Enable Image Enhancement" applique:
- **Denoising**: Algorithme Non-Local Means
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization
- **Sharpening**: Filtre de nettet\u00e9 optimis\u00e9
- **Brightness/Contrast**: Ajustement automatique

### Prompts Multiples
Le prompt contient plusieurs variations pour chaque classe:
- "transparent plastic bottle"
- "transparent PET bottle"  
- "clear plastic bottle"

Cela am\u00e9liore la robustesse de la d\u00e9tection.

### Post-Traitement
- **NMS Agressif**: IoU threshold = 0.1
- **Filtrage par Distance**: \u00c9limine les centres trop proches
- **Nettoyage Morphologique**: Fermeture et ouverture des masques
- **Plus Grand Contour**: Garde uniquement le contour principal

## \ud83d\udcdd Configuration Avanc\u00e9e

### Modifier le Code

Pour ajuster finement, \u00e9diter [app_with_models.py](app_with_models.py):

```python
# Ligne ~146: Seuils NMS
nms_idx = nms(boxes_xyxy_temp, logits, iou_threshold=0.1)  # Ajuster IoU

# Ligne ~185: Distance entre centres
boxes_xyxy_filtered, boxes, logits, phrases = remove_close_centers(
    boxes_xyxy_temp, boxes, logits, phrases, distance_threshold=0.05  # Ajuster
)

# Ligne ~218: Morphologie des masques
kernel = np.ones((5, 5), np.uint8)  # Ajuster taille du kernel
```

## \ud83c\udfaf Objectif Final

Obtenir des r\u00e9sultats similaires \u00e0 votre image exemple:
- \u2705 D\u00e9tection pr\u00e9cise de tous les objets plastiques
- \u2705 Classification correcte (bottle/film/tray)
- \u2705 Segmentation nette et pr\u00e9cise
- \u2705 Labels lisibles avec scores
- \u2705 Couleurs distinctives par type

## \ud83d\ude80 Workflow Recommand\u00e9

1. **Upload** une image de test
2. **S\u00e9lectionner** "\u267b\ufe0f All Plastic Items"
3. **Activer** "Enable Image Enhancement"
4. **Garder** les seuils par d\u00e9faut (0.22)
5. **Cliquer** sur "\ud83d\udd0d Run Detection"
6. **Ajuster** les seuils si n\u00e9cessaire
7. **T\u00e9l\u00e9charger** les r\u00e9sultats

---

**Bonne d\u00e9tection! \ud83d\udd0d\u267b\ufe0f**
