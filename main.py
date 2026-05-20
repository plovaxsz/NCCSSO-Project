"""Run all NCCSSO toy simulations and export plots/tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly_cohomology import sweep_obstruction
from src.brst_toy import sweep_brst
from src.clifford import evaluate_two_point_geometry, verify_clifford_relations
from src.graph_refinement import build_graph_refinement_result
from src.master_constraint import build_master_constraint_result, sweep_anomaly_strength
from src.minisuperspace import build_minisuperspace_model, compare_factorized_and_second_order, verify_clifford_pair
from src.plotting import (
    plot_anomaly_cancellation,
    plot_brst_master_constraint_spectrum,
    plot_brst_nilpotency_error,
    plot_classical_recovery_error,
    plot_commutator_norm_vs_delta,
    plot_eigenfunctions,
    plot_gap_vs_anomaly,
    plot_gluing_error,
    plot_graph_refinement_sequence,
    plot_kernel_dimension_vs_anomaly,
    plot_local_vs_global_states,
    plot_master_constraint_spectrum,
    plot_obstruction_vs_perturbation,
    plot_partner_potentials,
    plot_refinement_compatibility_errors,
    plot_semiclassical_expectations,
    plot_spectrum_comparison,
    plot_spectral_convergence,
    plot_superpotential_family,
    plot_two_point_distance_vs_mass,
)
from src.sheaf_gluing import generate_gluing_example, sweep_gluing_perturbation
from src.semiclassical import sweep_semiclassical
from src.spectral_triples import sweep_two_point_geometry
from src.utils import TABLES_DIR, ensure_output_dirs, finite_difference_first_derivative, finite_difference_second_derivative, normalize_vector, save_table_csv


def run_two_point() -> None:
    masses = np.linspace(0.25, 4.0, 40)
    sweep = sweep_two_point_geometry(masses, delta_a=1.0)
    plot_two_point_distance_vs_mass(sweep.masses, sweep.distances)
    plot_commutator_norm_vs_delta(np.linspace(0.0, 2.0, 60), np.linspace(0.0, 2.0, 60) * 1.5)
    geo = evaluate_two_point_geometry(2.0, 1.25)
    _ = verify_clifford_relations(), geo


def run_minisuperspace() -> None:
    a = np.linspace(0.4, 5.0, 240)
    models = [
        build_minisuperspace_model("linear", a, kind="linear", k=1.2),
        build_minisuperspace_model("cubic", a, kind="cubic", k=0.75, lam=0.02),
        build_minisuperspace_model("inverse_plus_linear", a, kind="inverse_plus_linear", alpha=1.0, beta=0.35),
    ]
    model = models[0]
    plot_superpotential_family(model.a, model.w)
    plot_partner_potentials(model.a, model.u_plus, model.u_minus)
    plot_spectrum_comparison(model.eigvals_plus[:8], model.eigvals_minus[:8])
    dx = float(model.a[1] - model.a[0])
    eigpair_1 = normalize_vector(model.eigvecs_plus[:, 0])
    eigpair_2 = normalize_vector(model.eigvecs_minus[:, 0])
    plot_eigenfunctions(model.a, [(eigpair_1, r"$H_+$ ground state"), (eigpair_2, r"$H_-$ ground state")])

    rows = []
    for item in models:
        for idx, val in enumerate(item.eigvals_plus[:5]):
            rows.append({"family": item.name, "sector": "plus", "mode": idx, "eigenvalue": float(val)})
        for idx, val in enumerate(item.eigvals_minus[:5]):
            rows.append({"family": item.name, "sector": "minus", "mode": idx, "eigenvalue": float(val)})
    save_table_csv(pd.DataFrame(rows), TABLES_DIR / "minisuperspace_eigenvalues.csv")

    spinor = np.concatenate([np.sin(a), np.cos(a)])
    dw_psi, dw2_psi = compare_factorized_and_second_order(a, model.w, spinor)
    _ = dw_psi, dw2_psi, verify_clifford_pair(), dx


def run_master_constraint() -> None:
    result = build_master_constraint_result(dimension=8, num_constraints=4, kernel_dimension=2, epsilon=0.0)
    plot_master_constraint_spectrum(result.eigenvalues)
    epsilons = np.linspace(0.0, 0.25, 30)
    sweep = sweep_anomaly_strength(epsilons, dimension=8, num_constraints=4, kernel_dimension=2)
    plot_gap_vs_anomaly(sweep.epsilons, sweep.smallest_eigenvalues)
    plot_kernel_dimension_vs_anomaly(sweep.epsilons, sweep.kernel_dimensions)
    save_table_csv(
        pd.DataFrame({"eigenvalue_index": np.arange(result.eigenvalues.size), "eigenvalue": result.eigenvalues}),
        TABLES_DIR / "master_constraint_spectrum.csv",
    )


def run_graph_refinement() -> None:
    result = build_graph_refinement_result(num_levels=5)
    plot_graph_refinement_sequence([level.graph for level in result.levels])
    plot_spectral_convergence([level.dirac_eigenvalues for level in result.levels], "Dirac Spectral Convergence", "dirac_spectral_convergence")
    plot_spectral_convergence([level.master_constraint_eigenvalues for level in result.levels], "Master Constraint Spectral Convergence", "master_constraint_spectral_convergence")
    plot_refinement_compatibility_errors(np.arange(result.dirac_errors.size), result.dirac_errors, result.master_constraint_errors)


def run_sheaf_gluing() -> None:
    exact = generate_gluing_example()
    sweep = sweep_gluing_perturbation(np.linspace(0.0, 0.5, 40))
    plot_gluing_error(sweep.perturbations, sweep.errors)
    plot_local_vs_global_states(exact.psi1, exact.psi2, exact.overlap_1, exact.overlap_2)


def run_anomaly_cohomology() -> None:
    sweep = sweep_obstruction(np.linspace(0.0, 0.4, 35))
    plot_obstruction_vs_perturbation(sweep.perturbations, sweep.obstruction_norms)
    plot_anomaly_cancellation(sweep.perturbations, sweep.obstruction_norms, sweep.corrected_norms)


def run_brst() -> None:
    sweep = sweep_brst(np.linspace(0.0, 0.25, 30))
    plot_brst_nilpotency_error(sweep.perturbations, sweep.nilpotency_errors)
    plot_brst_master_constraint_spectrum(sweep.master_spectrum)


def run_semiclassical_limit() -> None:
    x = np.linspace(-5.0, 5.0, 220)
    p0 = 1.5
    x0 = 0.6
    hbars = np.linspace(0.05, 0.8, 20)
    dx = float(x[1] - x[0])
    d1 = finite_difference_first_derivative(x.size, dx, periodic=False)
    d2 = -finite_difference_second_derivative(x.size, dx, periodic=False)
    potential = 0.35 * x**2
    m_op = d2 + np.diag(potential)
    classical_target = p0**2 + 0.35 * x0**2
    result = sweep_semiclassical(hbars, -1.0j * d1, m_op, x, center=x0, momentum=p0, classical_reference=classical_target)
    plot_semiclassical_expectations(hbars, np.real(result.expectation_D), np.real(result.expectation_D2), np.real(result.expectation_M))
    plot_classical_recovery_error(hbars, result.classical_error)


def main() -> None:
    ensure_output_dirs()
    run_two_point()
    run_minisuperspace()
    run_master_constraint()
    run_graph_refinement()
    run_sheaf_gluing()
    run_anomaly_cohomology()
    run_brst()
    run_semiclassical_limit()


if __name__ == "__main__":
    main()
