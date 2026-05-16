# Create a virtual environment in .venv and install requirements
python -m venv .venv
Write-Output "Activating .venv and installing requirements..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
Write-Output "Done. Use .\\.venv\\Scripts\\Activate.ps1 to activate the venv in PowerShell."
