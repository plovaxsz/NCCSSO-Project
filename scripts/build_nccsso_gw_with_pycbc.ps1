<#
.SYNOPSIS
  Helper to build `nccsso-gw` Docker image and install optional backends (`pycbc`, `lalsuite`).

USAGE
  Run from repository root with Docker installed:
    ./nccsso-computational-lab/scripts/build_nccsso_gw_with_pycbc.ps1
#>

param()

Set-StrictMode -Version Latest

$imageName = 'nccsso-gw:pycbc'
$context = Resolve-Path "..\..\nccsso-computational-lab"

Write-Host "Building base image from Dockerfile in $context..."
docker build -t $imageName $context

if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker build failed. Aborting."
    exit 1
}

Write-Host "Launching temporary container to install pycbc and lalsuite..."
$containerId = docker create $imageName pwsh -c "sleep 3600"
docker start $containerId | Out-Null

try {
    Write-Host "Installing pycbc and lalsuite inside container (may take several minutes)..."
    docker exec $containerId pwsh -Command "python -m pip install --upgrade pip && python -m pip install pycbc lalsuite"
    Write-Host "Committing new image as $imageName"
    docker commit $containerId $imageName
} finally {
    docker rm -f $containerId | Out-Null
}

Write-Host "Built image: $imageName"
