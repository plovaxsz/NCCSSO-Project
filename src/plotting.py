"""Plotting helpers for the NCCSSO computational lab."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .utils import PLOTS_DIR, ensure_output_dirs


ensure_output_dirs()


def _save_figure(fig: plt.Figure, stem: str) -> None:
    """Save a figure as both PNG and PDF in the standard results folder."""
    png = PLOTS_DIR / f"{stem}.png"
    pdf = PLOTS_DIR / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)


def plot_two_point_distance_vs_mass(masses: np.ndarray, distances: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(masses, distances, color="#1f77b4", lw=2, label=r"$d(1,2)=1/|m|$")
    ax.set_xlabel(r"Dirac mass $m$")
    ax.set_ylabel(r"Connes distance $d(1,2)$")
    ax.set_title("Two-Point Spectral Distance vs Dirac Mass")
    ax.legend()
    _save_figure(fig, "two_point_distance_vs_mass")


def plot_commutator_norm_vs_delta(delta_as: np.ndarray, commutator_norms: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(delta_as, commutator_norms, color="#d62728", lw=2, label=r"$\|[D,a]\|=|m|\,|\Delta a|$")
    ax.set_xlabel(r"State difference $|a_1-a_2|$")
    ax.set_ylabel(r"Commutator norm $\|[D,a]\|$")
    ax.set_title("Two-Point Commutator Norm")
    ax.legend()
    _save_figure(fig, "commutator_norm_vs_delta_a")


def plot_superpotential_family(a: np.ndarray, w: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(a, w, color="#2ca02c", lw=2)
    ax.set_xlabel(r"Scale factor $a$")
    ax.set_ylabel(r"Superpotential $W(a)$")
    ax.set_title("Minisuperspace Superpotential")
    _save_figure(fig, "minisuperspace_superpotential")


def plot_partner_potentials(a: np.ndarray, u_plus: np.ndarray, u_minus: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(a, u_plus, lw=2, label=r"$U_+(a)=W^2+W'$")
    ax.plot(a, u_minus, lw=2, label=r"$U_-(a)=W^2-W'$")
    ax.set_xlabel(r"Scale factor $a$")
    ax.set_ylabel(r"Potential")
    ax.set_title("Partner Wheeler-DeWitt Potentials")
    ax.legend()
    _save_figure(fig, "minisuperspace_partner_potentials")


def plot_eigenfunctions(a: np.ndarray, eigenpairs: list[tuple[np.ndarray, str]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for vec, label in eigenpairs:
        ax.plot(a, np.real(vec), lw=1.8, label=label)
    ax.set_xlabel(r"Scale factor $a$")
    ax.set_ylabel("Eigenfunction amplitude")
    ax.set_title("Minisuperspace Eigenfunctions")
    ax.legend()
    _save_figure(fig, "minisuperspace_eigenfunctions")


def plot_spectrum_comparison(eigvals_plus: np.ndarray, eigvals_minus: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(eigvals_plus.size), eigvals_plus, "o-", label=r"$H_+$")
    ax.plot(np.arange(eigvals_minus.size), eigvals_minus, "s-", label=r"$H_-$")
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("Partner Hamiltonian Spectrum Comparison")
    ax.legend()
    _save_figure(fig, "minisuperspace_spectrum_comparison")


def plot_master_constraint_spectrum(eigenvalues: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(eigenvalues.size), np.maximum(eigenvalues, 1e-16), "o-")
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"$\lambda_i$")
    ax.set_title("Master Constraint Spectrum")
    _save_figure(fig, "master_constraint_spectrum")


def plot_gap_vs_anomaly(epsilons: np.ndarray, smallest: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epsilons, smallest, lw=2)
    ax.set_xlabel(r"Anomaly strength $\epsilon$")
    ax.set_ylabel("Smallest eigenvalue")
    ax.set_title("Master Constraint Gap vs Anomaly Strength")
    _save_figure(fig, "master_constraint_gap_vs_anomaly")


def plot_kernel_dimension_vs_anomaly(epsilons: np.ndarray, kernel_dims: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(epsilons, kernel_dims, where="mid", lw=2)
    ax.set_xlabel(r"Anomaly strength $\epsilon$")
    ax.set_ylabel("Approximate kernel dimension")
    ax.set_title("Approximate Physical Kernel Dimension")
    _save_figure(fig, "physical_kernel_dimension_vs_anomaly")


def plot_graph_refinement_sequence(graphs: list[nx.Graph]) -> None:
    fig, axes = plt.subplots(1, len(graphs), figsize=(4 * len(graphs), 3))
    if len(graphs) == 1:
        axes = [axes]
    for ax, graph, idx in zip(axes, graphs, range(len(graphs))):
        pos = nx.spring_layout(graph, seed=idx)
        nx.draw_networkx(graph, pos=pos, ax=ax, node_size=250, font_size=8, with_labels=True)
        ax.set_title(f"Level {idx}")
        ax.axis("off")
    fig.suptitle("Graph Refinement Sequence")
    _save_figure(fig, "graph_refinement_sequence")


def plot_spectral_convergence(values: list[np.ndarray], title: str, stem: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for idx, eigvals in enumerate(values):
        ax.plot(np.arange(eigvals.size), eigvals, marker="o", label=f"Level {idx}")
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(title)
    ax.legend()
    _save_figure(fig, stem)


def plot_gluing_error(perturbations: np.ndarray, errors: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(perturbations, errors, lw=2)
    ax.set_xlabel(r"Perturbation strength")
    ax.set_ylabel(r"Gluing error $\epsilon_{\mathrm{glue}}$")
    ax.set_title("Sheaf Gluing Error")
    _save_figure(fig, "sheaf_gluing_error")


def plot_refinement_compatibility_errors(levels: np.ndarray, dirac_errors: np.ndarray, master_errors: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(levels, dirac_errors, marker="o", lw=2, label=r"$\epsilon_D(k)$")
    ax.plot(levels, master_errors, marker="s", lw=2, label=r"$\epsilon_M(k)$")
    ax.set_xlabel("Refinement level")
    ax.set_ylabel("Compatibility error")
    ax.set_title("Compatibility Error vs Refinement")
    ax.legend()
    _save_figure(fig, "gluing_error_vs_refinement")


def plot_local_vs_global_states(psi1: np.ndarray, psi2: np.ndarray, overlap_1: np.ndarray, overlap_2: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(np.arange(psi1.size) - 0.15, psi1, width=0.3, label=r"$\psi_1$")
    axes[0].bar(np.arange(psi2.size) + 0.15, psi2, width=0.3, label=r"$\psi_2$")
    axes[0].set_title("Local Physical States")
    axes[0].legend()
    axes[1].bar(np.arange(overlap_1.size) - 0.15, overlap_1, width=0.3, label=r"$r_{1,12}\psi_1$")
    axes[1].bar(np.arange(overlap_2.size) + 0.15, overlap_2, width=0.3, label=r"$r_{2,12}\psi_2$")
    axes[1].set_title("Overlap Restrictions")
    axes[1].legend()
    fig.suptitle("Local vs Global Physical States")
    _save_figure(fig, "local_vs_global_physical_states")


def plot_obstruction_vs_perturbation(perturbations: np.ndarray, norms: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(perturbations, norms, lw=2, label=r"$\|\alpha_{ij}+\alpha_{jk}+\alpha_{ki}\|$")
    ax.set_xlabel(r"Perturbation strength")
    ax.set_ylabel("Obstruction norm")
    ax.set_title("Cohomological Obstruction vs Perturbation")
    ax.legend()
    _save_figure(fig, "cohomology_obstruction_vs_perturbation")


def plot_anomaly_cancellation(perturbations: np.ndarray, norms: np.ndarray, corrected_norms: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(perturbations, norms, lw=2, label="Raw obstruction")
    ax.plot(perturbations, corrected_norms, lw=2, label="Corrected obstruction")
    ax.set_xlabel(r"Perturbation strength")
    ax.set_ylabel("Norm")
    ax.set_title("Anomaly Cancellation Demo")
    ax.legend()
    _save_figure(fig, "anomaly_cancellation_demo")


def plot_brst_nilpotency_error(perturbations: np.ndarray, errors: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(perturbations, errors, lw=2)
    ax.set_xlabel(r"Anomaly strength")
    ax.set_ylabel(r"$\|Q^2\|$")
    ax.set_title("BRST Nilpotency Error")
    _save_figure(fig, "brst_nilpotency_error")


def plot_brst_master_constraint_spectrum(eigenvalues: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(eigenvalues.size), np.maximum(eigenvalues, 1e-16), "o-")
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("BRST Master Constraint Spectrum")
    _save_figure(fig, "brst_master_constraint_spectrum")


def plot_semiclassical_expectations(hbars: np.ndarray, d_exp: np.ndarray, d2_exp: np.ndarray, m_exp: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hbars, d_exp, marker="o", label="<D>")
    ax.plot(hbars, d2_exp, marker="s", label="<D^2>")
    ax.plot(hbars, m_exp, marker="^", label="<M>")
    ax.set_xlabel(r"Effective $\hbar$")
    ax.set_ylabel("Expectation value")
    ax.set_title("Semiclassical Expectation Values")
    ax.legend()
    _save_figure(fig, "semiclassical_expectation_values")


def plot_classical_recovery_error(hbars: np.ndarray, errors: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hbars, errors, marker="o")
    ax.set_xlabel(r"Effective $\hbar$")
    ax.set_ylabel(r"$\Delta_{\mathrm{classical}}$")
    ax.set_title("Classical Recovery Error")
    _save_figure(fig, "classical_recovery_error")
