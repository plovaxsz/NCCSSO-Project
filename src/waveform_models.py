"""Waveform-model adapter with optional PN/IMR backends.

If `pycbc` or `lalsimulation` is available, the adapter generates a higher-
fidelity PN/IMR inspiral template. Otherwise it falls back to the existing
leading-order GR chirp baseline so the benchmark still runs on minimal
dependencies.
"""
from __future__ import annotations

import numpy as np

try:
    from .gr_waveforms import leading_order_chirp_template
except Exception:  # pragma: no cover - script-mode fallback
    from gr_waveforms import leading_order_chirp_template  # type: ignore


def _equal_mass_from_chirp_mass(chirp_mass_msun: float) -> tuple[float, float]:
    """Approximate component masses for an equal-mass binary with the given chirp mass."""
    m_component = float(chirp_mass_msun * (2.0 ** (1.0 / 5.0)))
    return m_component, m_component


def _pycbc_template(t: np.ndarray, chirp_mass_msun: float, approximant: str, f_lower: float) -> np.ndarray:
    try:
        from pycbc.waveform import get_td_waveform  # type: ignore
    except Exception as exc:
        raise ImportError("pycbc unavailable") from exc

    m1, m2 = _equal_mass_from_chirp_mass(chirp_mass_msun)
    # `get_td_waveform` returns hp, hc at an arbitrary sample rate and length.
    # We generate at the benchmark sampling rate and truncate/pad to the target grid.
    delta_t = float(t[1] - t[0]) if len(t) > 1 else 1.0 / 4096.0
    hp, _hc = get_td_waveform(
        approximant=approximant,
        mass1=m1,
        mass2=m2,
        delta_t=delta_t,
        f_lower=f_lower,
        distance=1.0,
    )
    hp = np.asarray(hp.numpy(), dtype=float)
    if hp.size >= t.size:
        return hp[: t.size]
    out = np.zeros(t.size, dtype=float)
    out[: hp.size] = hp
    return out


def _lalsimulation_template(t: np.ndarray, chirp_mass_msun: float, approximant: str, f_lower: float) -> np.ndarray:
    try:
        import lal  # type: ignore
        import lalsimulation as lalsim  # type: ignore
    except Exception as exc:
        raise ImportError("lalsimulation unavailable") from exc

    m1, m2 = _equal_mass_from_chirp_mass(chirp_mass_msun)
    delta_t = float(t[1] - t[0]) if len(t) > 1 else 1.0 / 4096.0
    # Use the TaylorT4 / IMR approximant path if available.
    approximant_id = getattr(lalsim, approximant, None)
    if approximant_id is None:
        approximant_id = lalsim.TaylorT4
    hp, _hc = lalsim.SimInspiralTD(
        m1 * lal.MSUN_SI,
        m2 * lal.MSUN_SI,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        delta_t,
        f_lower,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        approximant_id,
    )
    arr = np.asarray(hp.data.data, dtype=float)
    if arr.size >= t.size:
        return arr[: t.size]
    out = np.zeros(t.size, dtype=float)
    out[: arr.size] = arr
    return out


def generate_template(
    t: np.ndarray,
    chirp_mass_msun: float = 28.0,
    model: str = "auto",
    approximant: str = "IMRPhenomD",
    f_lower: float = 20.0,
) -> tuple[np.ndarray, str]:
    """Generate a template and return `(waveform, backend_name)`.

    model:
      - "auto": prefer PN/IMR backend if installed, else fallback.
      - "pycbc": require pycbc.
      - "lalsim": require lalsimulation.
      - "newtonian": use the existing leading-order baseline.
    """
    t = np.asarray(t, dtype=float)
    model = model.lower().strip()
    if model in {"newtonian", "lo", "leading_order"}:
        return leading_order_chirp_template(t, chirp_mass_msun=chirp_mass_msun, f_min=f_lower), "newtonian"

    # Map shorthand PN2.5 request to a concrete approximant where possible
    if model in {"pn2.5", "pn25"}:
        # prefer pycbc/lalsim TaylorT4 as a PN-based inspiral approximant
        approximant = "TaylorT4"
        model = "auto"

    if model in {"auto", "pycbc"}:
        try:
            return _pycbc_template(t, chirp_mass_msun, approximant=approximant, f_lower=f_lower), f"pycbc:{approximant}"
        except Exception:
            if model == "pycbc":
                raise

    if model in {"auto", "lalsim", "lalsimulation"}:
        try:
            return _lalsimulation_template(t, chirp_mass_msun, approximant=approximant, f_lower=f_lower), f"lalsimulation:{approximant}"
        except Exception:
            if model != "auto":
                raise

    return leading_order_chirp_template(t, chirp_mass_msun=chirp_mass_msun, f_min=f_lower), "newtonian"
