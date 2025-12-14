# Installation script for CLIP Plastic Detector
# PowerShell script

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "  CLIP Plastic Detector - Installation" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

# Check Python installation
Write-Host "[1/5] Checking Python installation..." -ForegroundColor Yellow
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Python is not installed or not in PATH" -ForegroundColor Red
    exit 1
}
Write-Host "Python found!" -ForegroundColor Green
Write-Host ""

# Create virtual environment
Write-Host "[2/5] Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv_clip") {
    Write-Host "Virtual environment already exists, skipping..." -ForegroundColor Yellow
} else {
    python -m venv venv_clip
    Write-Host "Virtual environment created!" -ForegroundColor Green
}
Write-Host ""

# Activate virtual environment
Write-Host "[3/5] Activating virtual environment..." -ForegroundColor Yellow
.\venv_clip\Scripts\Activate.ps1
Write-Host "Virtual environment activated!" -ForegroundColor Green
Write-Host ""

# Upgrade pip
Write-Host "[4/5] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip
Write-Host ""

# Install requirements
Write-Host "[5/5] Installing dependencies..." -ForegroundColor Yellow
Write-Host "This may take several minutes..." -ForegroundColor Cyan
pip install -r requirements_clip.txt
Write-Host ""

# Check if SAM checkpoint exists
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "  Checking Model Files" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

$samCheckpoint = "checkpoints\sam_vit_h_4b8939.pth"

if (Test-Path $samCheckpoint) {
    Write-Host "[OK] SAM checkpoint found: $samCheckpoint" -ForegroundColor Green
} else {
    Write-Host "[!] SAM checkpoint NOT found: $samCheckpoint" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Please download the SAM checkpoint:" -ForegroundColor Yellow
    Write-Host "1. Create 'checkpoints' folder if it doesn't exist" -ForegroundColor White
    Write-Host "2. Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -ForegroundColor White
    Write-Host "3. Place it in: checkpoints\sam_vit_h_4b8939.pth" -ForegroundColor White
    Write-Host ""
}

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "  Installation Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host ""
Write-Host "CLIP model will download automatically on first use." -ForegroundColor Cyan
Write-Host ""
Write-Host "To run the application:" -ForegroundColor Yellow
Write-Host "  .\run_clip.ps1" -ForegroundColor White
Write-Host ""
