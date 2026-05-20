"""Python conversions of MATLAB example stubs from `matlab/`.

These functions return numeric arrays and optionally save simple plots to `results/plots/` for reproducibility and testing.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def minisuperspace_clifford_factorization_py(save_plot: bool = True):
    a = np.linspace(0.4, 5.0, 200)
    k = 1.2
    W = k * a
    Wp = k * np.ones_like(a)
    Uplus = W ** 2 + Wp
    Uminus = W ** 2 - Wp
    if save_plot:
        plt.figure()
        plt.plot(a, W, linewidth=2)
        plt.xlabel("Scale factor a")
        plt.ylabel("W(a)")
        plt.title("Minisuperspace Superpotential")
        plt.savefig(PLOTS_DIR / "matlab_minisuperspace_W.png")
        plt.close()
        plt.figure()
        plt.plot(a, Uplus, linewidth=2, label="U_+")
        plt.plot(a, Uminus, linewidth=2, label="U_-")
        plt.xlabel("Scale factor a")
        plt.ylabel("Potential")
        plt.title("Partner Potentials")
        plt.legend()
        plt.savefig(PLOTS_DIR / "matlab_minisuperspace_potentials.png")
        plt.close()
    return {"a": a, "W": W, "Wp": Wp, "Uplus": Uplus, "Uminus": Uminus}


def master_constraint_spectrum_py(save_plot: bool = True):
    rng = np.random.default_rng(1234)
    C1 = np.diag([0, 0, 1, 2, 3, 4])
    C2 = np.diag([0, 0, 2, 1, 3, 4])
    M = C1.T @ C1 + C2.T @ C2
    eigs = np.linalg.eigvalsh(M)
    if save_plot:
        plt.figure()
        plt.plot(eigs, "o-")
        plt.xlabel("Index")
        plt.ylabel("Eigenvalue")
        plt.title("Master Constraint Spectrum")
        plt.savefig(PLOTS_DIR / "matlab_master_constraint_spectrum.png")
        plt.close()
    return {"matrix": M, "eigenvalues": eigs}


def graph_refinement_model_py(save_plot: bool = True):
    G1 = nx.Graph()
    G1.add_edges_from([(1, 2), (2, 3)])
    G2 = nx.Graph()
    G2.add_edges_from([(1, 2), (2, 3), (3, 4)])
    if save_plot:
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        nx.draw(G1, with_labels=True)
        plt.title("Level 1")
        plt.subplot(1, 2, 2)
        nx.draw(G2, with_labels=True)
        plt.title("Level 2")
        plt.savefig(PLOTS_DIR / "matlab_graph_refinement.png")
        plt.close()
    return {"G1": G1, "G2": G2}


__all__ = [
    "minisuperspace_clifford_factorization_py",
    "master_constraint_spectrum_py",
    "graph_refinement_model_py",
]
