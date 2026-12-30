"""HITS (Hyperlink-Induced Topic Search) — Hub ve Authority skorları.

    a(t+1) = Aᵀ · h(t)      (iyi otoriteye iyi merkezler bağlantı verir)
    h(t+1) = A  · a(t+1)    (iyi merkez iyi otoritelere bağlantı verir)

Her adımda vektörler birim norma (L2) ölçeklenir. Böylece a, AᵀA'nın;
h ise AAᵀ'nin baskın özvektörüne yakınsar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import WebGraph


@dataclass
class HITSResult:
    nodes: list[str]
    hubs: np.ndarray
    authorities: np.ndarray
    iterations: int
    converged: bool
    residuals: list[float] = field(repr=False)
    hub_history: np.ndarray = field(repr=False)
    authority_history: np.ndarray = field(repr=False)

    def top_hubs(self, k: int = 5) -> list[tuple[str, float]]:
        order = np.argsort(-self.hubs, kind="stable")[:k]
        return [(self.nodes[i], float(self.hubs[i])) for i in order]

    def top_authorities(self, k: int = 5) -> list[tuple[str, float]]:
        order = np.argsort(-self.authorities, kind="stable")[:k]
        return [(self.nodes[i], float(self.authorities[i])) for i in order]


class HITS:
    """HITS hesaplayıcı.

    Parametreler
    ------------
    norm : {"l2", "l1", "max"}
        Her iterasyondaki normalizasyon. Proje tanımı birim norm (L2) ister.
    tol : float
        Yakınsama eşiği: ||Δa||_1 + ||Δh||_1 < tol.
    """

    def __init__(self, tol: float = 1e-8, max_iter: int = 1000, norm: str = "l2") -> None:
        if norm not in {"l2", "l1", "max"}:
            raise ValueError("norm 'l2', 'l1' veya 'max' olmalı.")
        self.tol = tol
        self.max_iter = max_iter
        self.norm = norm

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.norm == "l2":
            s = np.linalg.norm(x)
        elif self.norm == "l1":
            s = np.abs(x).sum()
        else:
            s = np.abs(x).max()
        return x / s if s > 0 else x

    def fit(self, graph: WebGraph) -> HITSResult:
        a_mat = graph.adjacency
        n = graph.n
        h = self._normalize(np.ones(n))
        a = self._normalize(np.ones(n))
        hub_hist, auth_hist = [h.copy()], [a.copy()]
        residuals: list[float] = []
        converged = False

        for _ in range(self.max_iter):
            a_new = self._normalize(a_mat.T @ h)
            h_new = self._normalize(a_mat @ a_new)
            diff = float(np.abs(a_new - a).sum() + np.abs(h_new - h).sum())
            residuals.append(diff)
            a, h = a_new, h_new
            hub_hist.append(h.copy())
            auth_hist.append(a.copy())
            if diff < self.tol:
                converged = True
                break

        return HITSResult(
            nodes=list(graph.nodes),
            hubs=h,
            authorities=a,
            iterations=len(residuals),
            converged=converged,
            residuals=residuals,
            hub_history=np.array(hub_hist),
            authority_history=np.array(auth_hist),
        )
