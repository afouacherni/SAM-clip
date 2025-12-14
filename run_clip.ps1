# Run script for CLIP Plastic Detector
# PowerShell script

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "  CLIP Plastic Detector" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment exists
if (-not (Test-Path "venv_clip")) {
    Write-Host "Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run: .\install_clip.ps1" -ForegroundColor Yellow
    exit 1
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
.\venv_clip\Scripts\Activate.ps1

# Check if SAM checkpoint exists
$samCheckpoint = "checkpoints\sam_vit_h_4b8939.pth"
if (-not (Test-Path $samCheckpoint)) {
    Write-Host ""
    Write-Host "[WARNING] SAM checkpoint not found!" -ForegroundColor Yellow
    Write-Host "The application may not work properly." -ForegroundColor Yellow
    Write-Host "Please download: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -ForegroundColor Yellow
    Write-Host ""
}

# Run Streamlit application
Write-Host ""
Write-Host "Starting CLIP Plastic Detector..." -ForegroundColor Green
Write-Host "The application will open in your browser." -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the application" -ForegroundColor Yellow
Write-Host ""

streamlit run app_clip_detector.py
