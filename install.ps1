# Script d'installation pour Grounded-SAM Streamlit App

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "🚗 Installation Grounded-SAM Demo" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Vérifier Python
Write-Host "📋 Vérification de Python..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Python trouvé: $pythonVersion" -ForegroundColor Green
} else {
    Write-Host "❌ Python n'est pas installé ou n'est pas dans le PATH" -ForegroundColor Red
    exit 1
}

# Créer l'environnement virtuel
Write-Host ""
Write-Host "📦 Création de l'environnement virtuel..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "⚠️ L'environnement virtuel existe déjà" -ForegroundColor Yellow
} else {
    python -m venv venv
    Write-Host "✅ Environnement virtuel créé" -ForegroundColor Green
}

# Activer l'environnement virtuel
Write-Host ""
Write-Host "🔄 Activation de l'environnement virtuel..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

# Installer les dépendances de base
Write-Host ""
Write-Host "📥 Installation des dépendances de base..." -ForegroundColor Yellow
pip install --upgrade pip
pip install streamlit torch torchvision opencv-python Pillow numpy matplotlib pandas

Write-Host "✅ Dépendances de base installées" -ForegroundColor Green

# Créer le dossier checkpoints
Write-Host ""
Write-Host "📁 Création du dossier checkpoints..." -ForegroundColor Yellow
if (-not (Test-Path "checkpoints")) {
    New-Item -ItemType Directory -Path "checkpoints" | Out-Null
    Write-Host "✅ Dossier checkpoints créé" -ForegroundColor Green
} else {
    Write-Host "⚠️ Le dossier checkpoints existe déjà" -ForegroundColor Yellow
}

# Instructions pour télécharger les modèles
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "📥 TÉLÉCHARGEMENT DES MODÈLES" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Veuillez télécharger les modèles suivants :" -ForegroundColor Yellow
Write-Host ""
Write-Host "1. GroundingDINO:" -ForegroundColor White
Write-Host "   URL: https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth" -ForegroundColor Cyan
Write-Host "   → Placer dans: checkpoints\groundingdino_swint_ogc.pth" -ForegroundColor Gray
Write-Host ""
Write-Host "2. SAM:" -ForegroundColor White
Write-Host "   URL: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -ForegroundColor Cyan
Write-Host "   → Placer dans: checkpoints\sam_vit_h_4b8939.pth" -ForegroundColor Gray
Write-Host ""

# Cloner GroundingDINO
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "📦 CLONAGE DE GROUNDINGDINO" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

if (Test-Path "GroundingDINO") {
    Write-Host "⚠️ Le dossier GroundingDINO existe déjà" -ForegroundColor Yellow
} else {
    Write-Host "🔄 Clonage du repository GroundingDINO..." -ForegroundColor Yellow
    git clone https://github.com/IDEA-Research/GroundingDINO.git
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ GroundingDINO cloné avec succès" -ForegroundColor Green
    } else {
        Write-Host "❌ Erreur lors du clonage de GroundingDINO" -ForegroundColor Red
        Write-Host "Vous pouvez le faire manuellement avec: git clone https://github.com/IDEA-Research/GroundingDINO.git" -ForegroundColor Yellow
    }
}

# Résumé final
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "✅ INSTALLATION TERMINÉE" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📝 Prochaines étapes :" -ForegroundColor Yellow
Write-Host ""
Write-Host "1. Téléchargez les modèles (voir URLs ci-dessus)" -ForegroundColor White
Write-Host "2. Placez-les dans le dossier 'checkpoints'" -ForegroundColor White
Write-Host "3. Lancez l'application avec:" -ForegroundColor White
Write-Host "   streamlit run app.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "Ou pour la version de démo sans modèles:" -ForegroundColor White
Write-Host "   streamlit run app.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "Pour la version complète avec modèles:" -ForegroundColor White
Write-Host "   streamlit run app_with_models.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
