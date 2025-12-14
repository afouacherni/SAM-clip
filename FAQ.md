# ❓ FAQ - Questions Fréquentes

## 🚀 Installation et Configuration

### Q: Quelle version dois-je utiliser pour ma démo ?
**R:** Pour une démo rapide sans complications, utilisez **app.py** (version démo). Elle montre toute l'interface sans nécessiter les modèles volumineux. Pour une démo complète avec détection réelle, utilisez **app_with_models.py** (nécessite téléchargement des modèles).

### Q: Combien de temps prend l'installation complète ?
**R:** 
- Installation Python et dépendances : ~10 minutes
- Téléchargement des modèles : ~30-45 minutes (4.1 GB au total)
- Configuration : ~5 minutes
- **Total : ~1 heure**

### Q: Puis-je utiliser l'application sans GPU ?
**R:** Oui, mais le traitement sera plus lent (~10-15s par image au lieu de 2-3s). La version démo fonctionne parfaitement sans GPU.

### Q: Quels sont les prérequis système minimaux ?
**R:** 
- **Minimum** : Python 3.8+, 8 GB RAM, CPU moderne
- **Recommandé** : Python 3.10+, 16 GB RAM, GPU NVIDIA avec 8GB+ VRAM
- **Optimal** : Python 3.10+, 32 GB RAM, NVIDIA RTX 3090+

---

## 🎮 Utilisation

### Q: Comment choisir le bon prompt ?
**R:** 
1. Identifiez ce que vous voulez détecter
2. Utilisez des noms simples en anglais
3. Séparez par des points
4. Testez et ajustez
Consultez **PROMPTS_LIBRARY.md** pour des exemples.

### Q: Pourquoi aucune détection n'apparaît ?
**R:** Plusieurs causes possibles :
1. **Seuils trop élevés** → Diminuez box_threshold et text_threshold
2. **Prompt inadapté** → Utilisez des termes plus généraux
3. **Image de mauvaise qualité** → Utilisez une image plus nette
4. **Objets trop petits** → Utilisez une image avec objets plus grands

### Q: Trop de fausses détections, que faire ?
**R:** 
1. Augmentez les seuils (0.25 → 0.30 ou plus)
2. Utilisez des prompts plus spécifiques
3. Vérifiez que l'image est claire et bien éclairée

### Q: Quels formats d'image sont supportés ?
**R:** JPG, JPEG, PNG. Résolution recommandée : 800x600 à 1920x1080 pixels.

### Q: Puis-je traiter des vidéos ?
**R:** Non, actuellement l'application traite uniquement des images. Pour les vidéos, vous devrez extraire des frames.

---

## 🔧 Technique

### Q: Quelle est la différence entre GroundingDINO et SAM ?
**R:** 
- **GroundingDINO** : Détecte les objets en fonction d'un prompt textuel (boîtes englobantes)
- **SAM** : Segmente précisément les objets détectés (masques au pixel près)
- Ils travaillent ensemble dans un pipeline

### Q: Qu'est-ce que le "zero-shot learning" ?
**R:** C'est la capacité du modèle à détecter des objets qu'il n'a jamais vus pendant l'entraînement, simplement en les décrivant avec du texte.

### Q: Puis-je entraîner le modèle sur mes propres données ?
**R:** Oui, mais ce n'est pas nécessaire grâce au zero-shot learning. Si vous voulez améliorer la précision sur des cas spécifiques, vous pouvez fine-tuner GroundingDINO.

### Q: Combien de temps prend une détection ?
**R:** 
- **Avec GPU** : 2-3 secondes par image
- **Sans GPU** : 10-15 secondes par image
- Dépend aussi de la résolution de l'image

### Q: Quelle est la précision du modèle ?
**R:** 
- **Sur objets courants** : 80-90% de précision
- **Sur défauts subtils** : 60-75% de précision
- Dépend beaucoup de la qualité de l'image et du prompt

---

## 💾 Gestion des Fichiers

### Q: Où sont stockés les résultats ?
**R:** 
- Dans le navigateur (temporaire) pour la version simple
- Les exports peuvent être téléchargés manuellement
- Pour le batch : résultats sauvegardés dans `batch_results/`

### Q: Puis-je exporter les résultats dans différents formats ?
**R:** Actuellement : PNG pour les images annotées, JSON pour les rapports. D'autres formats peuvent être ajoutés.

### Q: Les modèles sont-ils inclus dans le projet ?
**R:** Non, ils doivent être téléchargés séparément (4.1 GB au total). Voir README.md pour les liens.

### Q: Puis-je supprimer les checkpoints après utilisation ?
**R:** Oui, mais vous devrez les re-télécharger pour utiliser la version complète. Gardez-les si vous comptez utiliser l'app régulièrement.

---

## 🐛 Dépannage

### Q: Erreur "Module 'groundingdino' not found"
**R:** 
1. Vérifiez que le dossier GroundingDINO est présent
2. Vérifiez que vous êtes dans le bon répertoire
3. Relancez : `git clone https://github.com/IDEA-Research/GroundingDINO.git`

### Q: Erreur "Checkpoint file not found"
**R:** 
1. Vérifiez que les fichiers .pth sont dans `checkpoints/`
2. Vérifiez les noms de fichiers (sensibles à la casse)
3. Re-téléchargez les modèles si nécessaire

### Q: L'application ne se lance pas
**R:** 
```powershell
# Vérifier l'installation de Streamlit
pip show streamlit

# Réinstaller si nécessaire
pip install --upgrade streamlit

# Lancer avec logs
streamlit run app.py --logger.level=debug
```

### Q: Erreur CUDA / GPU non détecté
**R:** 
```powershell
# Vérifier PyTorch et CUDA
python -c "import torch; print(torch.cuda.is_available())"
```
Si False, l'application basculera automatiquement en mode CPU.

### Q: L'image ne s'affiche pas après upload
**R:** 
1. Vérifiez le format de l'image (JPG, PNG)
2. Vérifiez la taille (<200 MB)
3. Essayez de convertir l'image en PNG
4. Redémarrez l'application

### Q: Erreur "Out of Memory"
**R:** 
1. Réduisez la résolution de l'image
2. Fermez d'autres applications
3. Traitez moins d'images en batch
4. Utilisez le mode CPU si le GPU manque de VRAM

---

## 🎓 Pour la Présentation

### Q: Combien de temps dure une démo complète ?
**R:** 
- **Démo rapide** : 5 minutes (1-2 images)
- **Démo standard** : 10 minutes (3-4 images + explication)
- **Démo complète** : 15-20 minutes (batch + statistiques)

### Q: Quelles images devrais-je préparer ?
**R:** Consultez **TEST_IMAGES_GUIDE.md**. Recommandation minimum :
1. Voiture complète (détection de pièces)
2. Accident/dommage (détection de défauts)
3. Intérieur (versatilité)
4. Gros plan pièce (précision)

### Q: Que faire si la détection échoue en direct ?
**R:** 
1. Ayez des images de secours testées à l'avance
2. Ajustez les seuils en direct (montrez la flexibilité)
3. Changez le prompt (montrez l'adaptabilité)
4. Utilisez la version démo comme backup

### Q: Points clés à mentionner pendant la démo ?
**R:** 
- ✅ Zero-shot learning (pas de réentraînement)
- ✅ Flexibilité des prompts textuels
- ✅ Segmentation précise au pixel
- ✅ Scalable pour production (batch)
- ✅ Applications multiples (qualité, sécurité, inventaire)

### Q: Limitations à connaître ?
**R:** 
- ⏱️ Vitesse (~2-3s/image avec GPU)
- 🔍 Précision sur défauts très subtils
- 💻 Meilleur avec GPU
- 📏 Difficultés avec objets très petits

---

## 🔄 Mises à Jour et Maintenance

### Q: Comment mettre à jour les dépendances ?
**R:** 
```powershell
pip install --upgrade -r requirements.txt
```

### Q: De nouvelles versions des modèles sont-elles disponibles ?
**R:** Vérifiez les repositories officiels :
- GroundingDINO : https://github.com/IDEA-Research/GroundingDINO
- SAM : https://github.com/facebookresearch/segment-anything

### Q: Puis-je utiliser SAM 2 ?
**R:** Oui, mais nécessite des modifications du code. SAM 2 offre de meilleures performances mais des modèles plus volumineux.

---

## 💡 Cas d'Usage

### Q: Quels sont les cas d'usage typiques ?
**R:** 
1. **Assurance** : Évaluation automatique des dommages
2. **Production** : Contrôle qualité en ligne
3. **Maintenance** : Inspection pré-maintenance
4. **Inventaire** : Comptage automatique de pièces
5. **Formation** : Démonstration pédagogique

### Q: Peut-on l'intégrer dans un système existant ?
**R:** Oui, l'application peut être adaptée pour :
- API REST
- Service microservice
- Pipeline de production
- Système de surveillance

### Q: Quelle précision pour la production ?
**R:** Pour une utilisation en production :
- Considérez un système hybride (IA + validation humaine)
- Fine-tunez sur vos données spécifiques
- Ajoutez des post-traitements
- Testez extensivement

---

## 📈 Performance et Optimisation

### Q: Comment améliorer la vitesse ?
**R:** 
1. Utilisez un GPU plus puissant
2. Réduisez la résolution des images
3. Optimisez avec TensorRT
4. Utilisez le batch processing

### Q: Comment améliorer la précision ?
**R:** 
1. Utilisez des images de meilleure qualité
2. Ajustez finement les seuils
3. Créez des prompts plus spécifiques
4. Envisagez le fine-tuning

### Q: Puis-je traiter plusieurs images simultanément ?
**R:** Oui, utilisez la fonctionnalité de traitement batch dans l'onglet "Traitement Batch".

---

## 🌐 Déploiement

### Q: Puis-je déployer cette application en ligne ?
**R:** Oui, options possibles :
- **Streamlit Cloud** : Gratuit mais limitations
- **Heroku** : Nécessite plan payant pour GPU
- **AWS/Azure/GCP** : Instances GPU recommandées
- **Docker** : Pour déploiement conteneurisé

### Q: L'application est-elle sécurisée pour la production ?
**R:** Le code actuel est pour démonstration. Pour la production, ajoutez :
- Authentification utilisateur
- Validation des uploads
- Gestion des erreurs robuste
- Logs et monitoring
- Sauvegarde des données

---

## 📞 Support

### Q: Où trouver plus d'informations ?
**R:** 
- **README.md** : Documentation complète
- **QUICK_START.md** : Guide rapide
- **PROMPTS_LIBRARY.md** : Bibliothèque de prompts
- **TEST_IMAGES_GUIDE.md** : Guide des images de test

### Q: Comment signaler un bug ou proposer une amélioration ?
**R:** Créez une issue sur le repository ou contactez le développeur.

### Q: Y a-t-il une communauté ou un forum ?
**R:** Consultez les discussions sur les repositories originaux :
- GroundingDINO GitHub Discussions
- Segment Anything GitHub Issues

---

## 🎯 Questions Bonus

### Q: Pourquoi "Grounded-SAM" ?
**R:** "Grounded" fait référence au fait que la détection est "ancrée" dans du texte (prompts), contrairement aux détecteurs traditionnels qui utilisent des classes prédéfinies.

### Q: Quelle est la différence avec YOLO ou Faster R-CNN ?
**R:** 
- **YOLO/Faster R-CNN** : Détectent uniquement des classes pré-entraînées
- **Grounded-SAM** : Peut détecter n'importe quoi via prompt textuel (zero-shot)

### Q: Peut-on l'utiliser pour autre chose que l'automobile ?
**R:** Absolument ! C'est un modèle généraliste utilisable pour :
- Industrie manufacturière
- Agriculture
- Médical
- Retail
- Sécurité
- Et bien plus...

---

**Une question non listée ?** Consultez la documentation ou testez directement avec l'application !
