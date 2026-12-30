"""PageRank: Power Iteration ve Teleportation.

Rastgele gezgin (random surfer) modeli:
    - α olasılıkla bulunduğu sayfadaki bağlantılardan birini rastgele izler,
    - (1 - α) olasılıkla rastgele bir sayfaya ışınlanır (teleportation).

Güncelleme (r satır vektörü, M satır-stokastik geçiş matrisi):
    r(t+1) = α · r(t) · M  +  (1 - α) / N · 1

α = 1 iken teleportation kapalıdır; bu durumda Spider Trap ve Dead End
problemleri ortaya çıkar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .graph import WebGraph


class DeadEndStrategy(str, Enum):
    """Ölü yollardaki (çıkışı olmayan sayfalar) olasılık kütlesinin akıbeti."""

    LEAK = "leak"          # Düzeltme yok: kütle sızar, toplam < 1 olur
    TELEPORT = "teleport"  # Ölü yoldan her zaman rastgele bir sayfaya ışınlan
    RENORMALIZE = "renormalize"  # Kaybolan kütleyi her adımda tüm düğümlere yay (sızıntıyı telafi et)


@dataclass
class PageRankResult:
    nodes: list[str]
    scores: np.ndarray
    iterations: int
    converged: bool
    residuals: list[float] = field(repr=False)  # her adımdaki L1 farkı
    history: np.ndarray = field(repr=False)     # (iterasyon+1) x N skorlar
    total_mass: list[float] = field(repr=False)  # her adımdaki ∑ r

    def ranking(self, top: int | None = None) -> list[tuple[str, float]]:
        order = np.argsort(-self.scores, kind="stable")
        if top is not None:
            order = order[:top]
        return [(self.nodes[i], float(self.scores[i])) for i in order]

    def as_dict(self) -> dict[str, float]:
        return {n: float(s) for n, s in zip(self.nodes, self.scores)}


class PageRank:
    """Power Iteration ile PageRank hesaplayıcı.

    Parametreler
    ------------
    alpha : float
        Sönümleme faktörü (damping), bağlantı izleme olasılığı. Varsayılan 0.85.
        α = 1 teleportation'ı kapatır.
    tol : float
        Yakınsama eşiği: ||r(t+1) - r(t)||_1 < tol.
    max_iter : int
        En fazla iterasyon sayısı.
    dead_ends : DeadEndStrategy
        Ölü yol stratejisi.
    personalization : dict | None
        Işınlanma vektörü (Topic-Sensitive PageRank). None ise uniform.
    """

    def __init__(
        self,
        alpha: float = 0.85,
        tol: float = 1e-8,
        max_iter: int = 1000,
        dead_ends: DeadEndStrategy | str = DeadEndStrategy.TELEPORT,
        personalization: dict[str, float] | None = None,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha [0, 1] aralığında olmalı.")
        if tol <= 0:
            raise ValueError("tol pozitif olmalı.")
        if max_iter < 1:
            raise ValueError("max_iter en az 1 olmalı.")
        self.alpha = alpha
        self.tol = tol
        self.max_iter = max_iter
        self.dead_ends = DeadEndStrategy(dead_ends)
        self.personalization = personalization

    # ------------------------------------------------------------------ #
    @staticmethod
    def transition_matrix(graph: WebGraph) -> np.ndarray:
        """Satır-stokastik geçiş (yönlendirme) matrisi M.

        M[i, j] = 1 / out(i), eğer i -> j. Ölü yol satırları sıfır kalır.
        """
        out = graph.out_degree
        m = np.zeros_like(graph.adjacency)
        nz = out > 0
        m[nz] = graph.adjacency[nz] / out[nz, None]
        return m

    def google_matrix(self, graph: WebGraph) -> np.ndarray:
        """Açık Google matrisi G (küçük grafiklerde inceleme ve doğrulama için).

        Ölü yol satırları TELEPORT stratejisinde uniform olarak doldurulur.
        """
        n = graph.n
        m = self.transition_matrix(graph)
        v = self._teleport_vector(graph)
        if self.dead_ends is DeadEndStrategy.TELEPORT:
            m[graph.out_degree == 0] = v
        return self.alpha * m + (1 - self.alpha) * np.outer(np.ones(n), v)

    def _teleport_vector(self, graph: WebGraph) -> np.ndarray:
        if self.personalization is None:
            return np.full(graph.n, 1.0 / graph.n)
        v = np.array([self.personalization.get(n, 0.0) for n in graph.nodes], float)
        if v.sum() <= 0 or (v < 0).any():
            raise ValueError("personalization negatif olmayan ve toplamı > 0 olmalı.")
        return v / v.sum()

    # ------------------------------------------------------------------ #
    def fit(self, graph: WebGraph, r0: np.ndarray | None = None) -> PageRankResult:
        n = graph.n
        m = self.transition_matrix(graph)
        dangling = graph.out_degree == 0
        v = self._teleport_vector(graph)
        a = self.alpha

        r = np.full(n, 1.0 / n) if r0 is None else np.asarray(r0, float).copy()
        history = [r.copy()]
        residuals: list[float] = []
        masses = [float(r.sum())]
        converged = False

        for _ in range(self.max_iter):
            # Bağlantı izleme kısmı: r · M (seyrek olmayan, küçük/orta grafikler için yeterli)
            r_new = a * (r @ m)
            dangling_mass = r[dangling].sum()

            if self.dead_ends is DeadEndStrategy.TELEPORT:
                # Ölü yoldaki gezgin her zaman ışınlanır
                r_new += a * dangling_mass * v
                r_new += (1 - a) * r.sum() * v
            elif self.dead_ends is DeadEndStrategy.LEAK:
                # Ölü yolda kütle kaybolur; her adımda sabit (1-α)/N teleport eklenir.
                # α < 1 iken toplam kütle 1'in altında bir değere oturur, α = 1 iken 0'a gider.
                r_new += (1 - a) * v
            else:  # RENORMALIZE (MMDS kitabındaki yaklaşım)
                r_new += (1 - a) * v
                s = r_new.sum()
                if s > 0:
                    r_new /= s

            diff = float(np.abs(r_new - r).sum())
            residuals.append(diff)
            r = r_new
            history.append(r.copy())
            masses.append(float(r.sum()))
            if diff < self.tol:
                converged = True
                break

        return PageRankResult(
            nodes=list(graph.nodes),
            scores=r,
            iterations=len(residuals),
            converged=converged,
            residuals=residuals,
            history=np.array(history),
            total_mass=masses,
        )
