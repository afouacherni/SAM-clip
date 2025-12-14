# Script de lancement rapide pour Grounded-SAM Streamlit App

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "🚗 Lancement Grounded-SAM Demo" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Vérifier si l'environnement virtuel existe
if (Test-Path "venv") {
    Write-Host "✅ Environnement virtuel détecté" -ForegroundColor Green
    Write-Host "🔄 Activation..." -ForegroundColor Yellow
    & ".\venv\Scripts\Activate.ps1"
} else {
    Write-Host "⚠️ Environnement virtuel non trouvé" -ForegroundColor Yellow
    Write-Host "💡 Exécutez d'abord: .\install.ps1" -ForegroundColor Cyan
    Write-Host ""
    $response = Read-Host "Voulez-vous utiliser Python global ? (o/n)"
    if ($response -ne "o" -and $response -ne "O") {
        exit 0
    }
}

# Vérifier la présence des modèles
Write-Host ""
Write-Host "📋 Vérification des fichiers..." -ForegroundColor Yellow

$groundingdinoExists = Test-Path "checkpoints\groundingdino_swint_ogc.pth"
$samExists = Test-Path "checkpoints\sam_vit_h_4b8939.pth"
$groundingdinoRepoExists = Test-Path "GroundingDINO"

if ($groundingdinoExists) {
    Write-Host "✅ GroundingDINO checkpoint trouvé" -ForegroundColor Green
} else {
    Write-Host "❌ GroundingDINO checkpoint manquant" -ForegroundColor Red
}

if ($samExists) {
    Write-Host "✅ SAM checkpoint trouvé" -ForegroundColor Green
} else {
    Write-Host "❌ SAM checkpoint manquant" -ForegroundColor Red
}

if ($groundingdinoRepoExists) {
    Write-Host "✅ Repository GroundingDINO trouvé" -ForegroundColor Green
} else {
    Write-Host "❌ Repository GroundingDINO manquant" -ForegroundColor Red
}

Write-Host ""

# Choisir quelle version lancer
if ($groundingdinoExists -and $samExists -and $groundingdinoRepoExists) {
    Write-Host "🎉 Tous les fichiers sont présents !" -ForegroundColor Green
    Write-Host ""
    Write-Host "Quelle version voulez-vous lancer ?" -ForegroundColor Yellow
    Write-Host "1. Version complète avec modèles (app_with_models.py)" -ForegroundColor Cyan
    Write-Host "2. Version démo sans modèles (app.py)" -ForegroundColor Cyan
    Write-Host ""
    $choice = Read-Host "Choisissez (1 ou 2)"
    
    if ($choice -eq "1") {
        Write-Host ""
        Write-Host "🚀 Lancement de la version complète..." -ForegroundColor Green
        Write-Host "🌐 L'application s'ouvrira dans votre navigateur" -ForegroundColor Cyan
        Write-Host ""
        streamlit run app_with_models.py
    } else {
        Write-Host ""
        Write-Host "🚀 Lancement de la version démo..." -ForegroundColor Green
        Write-Host "🌐 L'application s'ouvrira dans votre navigateur" -ForegroundColor Cyan
        Write-Host ""
        streamlit run app.py
    }
} else {
    Write-Host "⚠️ Certains fichiers sont manquants" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Options :" -ForegroundColor Yellow
    Write-Host "1. Lancer la version démo (sans modèles)" -ForegroundColor Cyan
    Write-Host "2. Afficher les instructions d'installation" -ForegroundColor Cyan
    Write-Host "3. Annuler" -ForegroundColor Cyan
    Write-Host ""
    $choice = Read-Host "Choisissez (1, 2 ou 3)"
    
    if ($choice -eq "1") {
        Write-Host ""
        Write-Host "🚀 Lancement de la version démo..." -ForegroundColor Green
        Write-Host "🌐 L'application s'ouvrira dans votre navigateur" -ForegroundColor Cyan
        Write-Host ""
        streamlit run app.py
    } elseif ($choice -eq "2") {
        Write-Host ""
        Write-Host "========================================" -ForegroundColor Cyan
        Write-Host "📥 INSTRUCTIONS D'INSTALLATION" -ForegroundColor Cyan
        Write-Host "========================================" -ForegroundColor Cyan
        Write-Host ""
        
        if (-not $groundingdinoExists) {
            Write-Host "1. Téléchargez GroundingDINO:" -ForegroundColor Yellow
            Write-Host "   https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth" -ForegroundColor Cyan
            Write-Host "   → Placer dans: checkpoints\groundingdino_swint_ogc.pth" -ForegroundColor Gray
            Write-Host ""
        }
        
        if (-not $samExists) {
            Write-Host "2. Téléchargez SAM:" -ForegroundColor Yellow
            Write-Host "   https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -ForegroundColor Cyan
            Write-Host "   → Placer dans: checkpoints\sam_vit_h_4b8939.pth" -ForegroundColor Gray
            Write-Host ""
        }
        
        if (-not $groundingdinoRepoExists) {
            Write-Host "3. Clonez le repository GroundingDINO:" -ForegroundColor Yellow
            Write-Host "   git clone https://github.com/IDEA-Research/GroundingDINO.git" -ForegroundColor Cyan
            Write-Host ""
        }
        
        Write-Host "Ensuite relancez ce script." -ForegroundColor White
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
