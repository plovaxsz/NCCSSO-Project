#!/bin/sh
set -e
python -m pip install --upgrade pip
python -m pip install pycbc lalsuite
python - <<'PY'
import pycbc.waveform
import lalsimulation as lalsim
print('pycbc ok', hasattr(pycbc.waveform,'get_td_waveform'))
print('lalsim ok', hasattr(lalsim,'SimInspiralTD'))
PY
