"""Web Bağlantı Grafiği (Adjacency Matrix) oluşturma.

Komşuluk matrisi A için A[i, j] = 1, i sayfasından j sayfasına bağlantı (i -> j)
olduğu anlamına gelir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass
class WebGraph:
    """Yönlü web grafiği: düğümler (sayfalar) ve kenarlar (bağlantılar)."""

    nodes: list[str]
    adjacency: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        n = len(self.nodes)
        if self.adjacency.shape != (n, n):
            raise ValueError(
                f"Komşuluk matrisi {n}x{n} olmalı, {self.adjacency.shape} verildi."
            )
        if len(set(self.nodes)) != n:
            raise ValueError("Düğüm adları benzersiz olmalı.")
        self.adjacency = (self.adjacency != 0).astype(float)

    # ------------------------------------------------------------------ #
    # Oluşturucular
    # ------------------------------------------------------------------ #
    @classmethod
    def from_edges(
        cls, edges: Iterable[tuple[str, str]], nodes: Sequence[str] | None = None
    ) -> "WebGraph":
        """(kaynak, hedef) kenar listesinden grafik oluşturur."""
        edges = list(edges)
        if nodes is None:
            seen: dict[str, None] = {}
            for u, v in edges:
                seen.setdefault(u, None)
                seen.setdefault(v, None)
            nodes = list(seen)
        nodes = list(nodes)
        index = {name: i for i, name in enumerate(nodes)}
        a = np.zeros((len(nodes), len(nodes)))
        for u, v in edges:
            if u not in index or v not in index:
                raise ValueError(f"Bilinmeyen düğüm içeren kenar: {u} -> {v}")
            a[index[u], index[v]] = 1.0
        return cls(nodes, a)

    @classmethod
    def from_file(cls, path: str | Path) -> "WebGraph":
        """Her satırında 'kaynak hedef' bulunan kenar listesi dosyasını okur.

        '#' ile başlayan satırlar yorum kabul edilir. Tek kelimelik satır,
        hiç bağlantısı olmayan bir düğüm tanımlar.
        """
        edges: list[tuple[str, str]] = []
        nodes: dict[str, None] = {}
        for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 1:
                nodes.setdefault(parts[0], None)
            elif len(parts) == 2:
                nodes.setdefault(parts[0], None)
                nodes.setdefault(parts[1], None)
                edges.append((parts[0], parts[1]))
            else:
                raise ValueError(f"{path}:{line_no} satırı hatalı: {raw!r}")
        return cls.from_edges(edges, list(nodes))

    @classmethod
    def random(
        cls, n: int, avg_out_degree: float = 4.0, seed: int | None = 42,
        allow_dead_ends: bool = False,
    ) -> "WebGraph":
        """Sentetik rastgele web grafiği (Erdős–Rényi benzeri, yönlü).

        allow_dead_ends=False ise çıkış bağlantısı olmayan her düğüme rastgele
        bir bağlantı eklenir.
        """
        if n < 2:
            raise ValueError("En az 2 düğüm gerekli.")
        rng = np.random.default_rng(seed)
        p = min(avg_out_degree / (n - 1), 1.0)
        a = (rng.random((n, n)) < p).astype(float)
        np.fill_diagonal(a, 0.0)
        if not allow_dead_ends:
            for i in np.where(a.sum(axis=1) == 0)[0]:
                j = rng.choice([k for k in range(n) if k != i])
                a[i, j] = 1.0
        return cls([f"P{i}" for i in range(n)], a)

    @classmethod
    def scale_free(cls, n: int, m: int = 3, seed: int | None = 42) -> "WebGraph":
        """Tercihli bağlanma (preferential attachment) ile ölçekten bağımsız grafik.

        Gerçek web'e daha çok benzer: az sayıda sayfa çok fazla gelen bağlantı alır.
        Her yeni sayfa, gelen bağlantı sayısıyla orantılı olasılıkla seçilen
        m mevcut sayfaya bağlantı verir.
        """
        if n <= m:
            raise ValueError("n, m'den büyük olmalı.")
        rng = np.random.default_rng(seed)
        a = np.zeros((n, n))
        # Başlangıç: ilk m+1 düğüm birbirine tam bağlı
        for i in range(m + 1):
            for j in range(m + 1):
                if i != j:
                    a[i, j] = 1.0
        for new in range(m + 1, n):
            indeg = a[:new, :new].sum(axis=0) + 1.0
            targets = rng.choice(new, size=m, replace=False, p=indeg / indeg.sum())
            a[new, targets] = 1.0
            # Bazı eski sayfalar yeni sayfaya geri bağlantı verir
            if rng.random() < 0.3:
                a[rng.integers(0, new), new] = 1.0
        return cls([f"P{i}" for i in range(n)], a)

    def with_spider_trap(
        self, size: int = 2, n_sources: int = 5, seed: int | None = 0, prefix: str = "TUZAK"
    ) -> "WebGraph":
        """Grafiğe 'size' sayfalık bir örümcek kapanı ekleyip yeni grafik döndürür.

        Tuzak sayfaları bir halka oluşturur (yalnızca birbirine bağlıdır);
        rastgele seçilen 'n_sources' mevcut sayfa tuzağın ilk sayfasına bağlantı verir.
        """
        rng = np.random.default_rng(seed)
        n = self.n
        names = [f"{prefix}{i + 1}" for i in range(size)]
        k = 1
        while any(nm in self.nodes for nm in names):
            names = [f"{prefix}{k}_{i + 1}" for i in range(size)]
            k += 1
        adj = np.zeros((n + size, n + size))
        adj[:n, :n] = self.adjacency
        for src in rng.choice(n, min(n_sources, n), replace=False):
            adj[src, n] = 1.0
        for i in range(size):
            adj[n + i, n + (i + 1) % size] = 1.0
        return WebGraph(self.nodes + names, adj)

    # ------------------------------------------------------------------ #
    # Özellikler
    # ------------------------------------------------------------------ #
    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def out_degree(self) -> np.ndarray:
        return self.adjacency.sum(axis=1)

    @property
    def in_degree(self) -> np.ndarray:
        return self.adjacency.sum(axis=0)

    @property
    def dead_ends(self) -> list[str]:
        """Çıkış bağlantısı olmayan sayfalar (Dead End / Ölü Yol)."""
        return [self.nodes[i] for i in np.where(self.out_degree == 0)[0]]

    def spider_traps(self) -> list[list[str]]:
        """Dışarı çıkış yolu olmayan güçlü bağlı bileşenleri bulur (Spider Trap).

        Bir küme, tüm çıkış bağlantıları yine kendi içinde kalıyorsa ve en az
        bir iç bağlantıya sahipse örümcek kapanıdır. Tek düğümlü bir ölü yol
        tuzak sayılmaz (onun hiç çıkışı yoktur).
        """
        traps = []
        for comp in self._strongly_connected_components():
            comp_set = set(comp)
            out_targets = {
                j for i in comp for j in np.where(self.adjacency[i] > 0)[0]
            }
            # Grafiğin tamamı kapalı bir küme olsa da "kapan" sayılmaz: gezginin
            # kaçabileceği bir dış dünya yoktur, skor zaten herkese dağılır.
            if out_targets and out_targets <= comp_set and len(comp) < self.n:
                traps.append([self.nodes[i] for i in sorted(comp)])
        return traps

    def edge_count(self) -> int:
        return int(self.adjacency.sum())

    def edges(self) -> list[tuple[str, str]]:
        rows, cols = np.nonzero(self.adjacency)
        return [(self.nodes[i], self.nodes[j]) for i, j in zip(rows, cols)]

    def summary(self) -> str:
        traps = self.spider_traps()
        return (
            f"Düğüm: {self.n}, Kenar: {self.edge_count()}, "
            f"Ölü yol: {self.dead_ends or 'yok'}, "
            f"Örümcek kapanı: {traps or 'yok'}"
        )

    # ------------------------------------------------------------------ #
    # Yardımcılar
    # ------------------------------------------------------------------ #
    def _strongly_connected_components(self) -> list[list[int]]:
        """Tarjan algoritması (yinelemeli sürüm)."""
        n = self.n
        neighbors = [list(np.where(self.adjacency[i] > 0)[0]) for i in range(n)]
        index_counter = 0
        index = [-1] * n
        low = [0] * n
        on_stack = [False] * n
        stack: list[int] = []
        result: list[list[int]] = []

        for root in range(n):
            if index[root] != -1:
                continue
            work = [(root, 0)]
            while work:
                v, pi = work[-1]
                if pi == 0:
                    index[v] = low[v] = index_counter
                    index_counter += 1
                    stack.append(v)
                    on_stack[v] = True
                recurse = False
                for k in range(pi, len(neighbors[v])):
                    w = neighbors[v][k]
                    if index[w] == -1:
                        work[-1] = (v, k + 1)
                        work.append((w, 0))
                        recurse = True
                        break
                    if on_stack[w]:
                        low[v] = min(low[v], index[w])
                if recurse:
                    continue
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    result.append(comp)
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
        return result
