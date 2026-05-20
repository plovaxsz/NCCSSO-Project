"""Graph-refinement toy models for spectral convergence."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class GraphRefinementLevel:
    level: int
    graph: nx.Graph
    dirac: np.ndarray
    master_constraint: np.ndarray
    dirac_eigenvalues: np.ndarray
    master_constraint_eigenvalues: np.ndarray


@dataclass(frozen=True)
class GraphRefinementResult:
    levels: list[GraphRefinementLevel]
    dirac_errors: np.ndarray
    master_constraint_errors: np.ndarray


def path_graph_refinement(level: int) -> nx.Graph:
    """A simple refinement sequence by subdividing a path graph."""
    return nx.path_graph(level + 2)


def graph_dirac_matrix(graph: nx.Graph, weight_scale: float = 1.0) -> np.ndarray:
    """Build a symmetric Dirac-type matrix from the graph adjacency."""
    n = graph.number_of_nodes()
    mat = np.zeros((n, n), dtype=float)
    for i, j in graph.edges():
        mat[i, j] = weight_scale
        mat[j, i] = weight_scale
    degrees = np.array([graph.degree(v) for v in graph.nodes()], dtype=float)
    return mat - np.diag(0.25 * degrees)


def graph_master_constraint(graph: nx.Graph) -> np.ndarray:
    """Toy Master Constraint on a graph, combining D^2 with a mild confinement term."""
    d = graph_dirac_matrix(graph)
    regularizer = 0.15 * np.eye(graph.number_of_nodes())
    return d.T @ d + regularizer


def refinement_embedding(coarse_n: int, fine_n: int) -> np.ndarray:
    """Linear interpolation embedding from coarse to fine grid nodes."""
    if fine_n < coarse_n:
        raise ValueError("fine_n must be >= coarse_n")
    r = np.zeros((fine_n, coarse_n), dtype=float)
    coarse_positions = np.linspace(0.0, 1.0, coarse_n)
    fine_positions = np.linspace(0.0, 1.0, fine_n)
    for j, x in enumerate(fine_positions):
        if x <= coarse_positions[0]:
            r[j, 0] = 1.0
        elif x >= coarse_positions[-1]:
            r[j, -1] = 1.0
        else:
            idx = np.searchsorted(coarse_positions, x) - 1
            x0, x1 = coarse_positions[idx], coarse_positions[idx + 1]
            t = (x - x0) / (x1 - x0)
            r[j, idx] = 1.0 - t
            r[j, idx + 1] = t
    return r


def operator_compatibility_error(fine_op: np.ndarray, refine_map: np.ndarray, coarse_op: np.ndarray) -> float:
    """Compute || fine_op R - R coarse_op ||_F."""
    diff = fine_op @ refine_map - refine_map @ coarse_op
    return float(np.linalg.norm(diff, ord="fro"))


def build_graph_refinement_result(num_levels: int = 5) -> GraphRefinementResult:
    """Create a full refinement chain and compatibility diagnostics."""
    levels: list[GraphRefinementLevel] = []
    dirac_errors = []
    master_errors = []
    previous_dirac = None
    previous_master = None
    previous_n = None
    for level in range(num_levels):
        graph = path_graph_refinement(level)
        d = graph_dirac_matrix(graph)
        m = graph_master_constraint(graph)
        eigvals_d = eigh(d, eigvals_only=True)
        eigvals_m = eigh(m, eigvals_only=True)
        levels.append(
            GraphRefinementLevel(
                level=level,
                graph=graph,
                dirac=d,
                master_constraint=m,
                dirac_eigenvalues=eigvals_d,
                master_constraint_eigenvalues=eigvals_m,
            )
        )
        if previous_dirac is not None and previous_n is not None:
            r = refinement_embedding(previous_n, graph.number_of_nodes())
            dirac_errors.append(operator_compatibility_error(d, r, previous_dirac))
            master_errors.append(operator_compatibility_error(m, r, previous_master))
        previous_dirac = d
        previous_master = m
        previous_n = graph.number_of_nodes()
    return GraphRefinementResult(
        levels=levels,
        dirac_errors=np.array(dirac_errors, dtype=float),
        master_constraint_errors=np.array(master_errors, dtype=float),
    )
