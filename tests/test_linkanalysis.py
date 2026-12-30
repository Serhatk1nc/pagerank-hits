"""Birim testleri: sonuçlar NetworkX referans uygulamasıyla karşılaştırılır.

Çalıştırma:  python -m pytest tests -q
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linkanalysis import HITS, PageRank, WebGraph  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def to_nx(g: WebGraph) -> nx.DiGraph:
    d = nx.DiGraph()
    d.add_nodes_from(g.nodes)
    d.add_edges_from(g.edges())
    return d


@pytest.mark.parametrize("graph", [
    WebGraph.from_file(DATA / "ornek_web.txt"),
    WebGraph.from_file(DATA / "dead_end.txt"),
    WebGraph.from_file(DATA / "universite_sitesi.txt"),
    WebGraph.random(80, seed=1),
    WebGraph.random(60, seed=3, allow_dead_ends=True),
    WebGraph.scale_free(100, seed=7),
])
@pytest.mark.parametrize("alpha", [0.5, 0.85, 0.99])
def test_pagerank_matches_networkx(graph, alpha):
    ours = PageRank(alpha=alpha, tol=1e-12, max_iter=10000).fit(graph).as_dict()
    ref = nx.pagerank(to_nx(graph), alpha=alpha, tol=1e-14, max_iter=10000)
    for n in graph.nodes:
        assert ours[n] == pytest.approx(ref[n], abs=1e-8)


def test_pagerank_matches_eigenvector():
    g = WebGraph.random(40, seed=5)
    pr = PageRank(alpha=0.85, tol=1e-13)
    r = pr.fit(g).scores
    G = pr.google_matrix(g)
    w, v = np.linalg.eig(G.T)
    principal = np.real(v[:, np.argmax(np.real(w))])
    principal /= principal.sum()
    assert np.allclose(r, principal, atol=1e-9)


def test_classic_example_values():
    # α = 1 iken y,a,m örneğinin bilinen çözümü: (2/5, 2/5, 1/5)
    g = WebGraph.from_file(DATA / "ornek_web.txt")
    r = PageRank(alpha=1.0, tol=1e-12).fit(g).as_dict()
    assert r["Y"] == pytest.approx(0.4, abs=1e-6)
    assert r["A"] == pytest.approx(0.4, abs=1e-6)
    assert r["M"] == pytest.approx(0.2, abs=1e-6)


def test_spider_trap_absorbs_all_mass_without_teleport():
    g = WebGraph.from_file(DATA / "spider_trap.txt")
    r = PageRank(alpha=1.0, tol=1e-12, max_iter=5000).fit(g).as_dict()
    assert r["M"] == pytest.approx(1.0, abs=1e-6)
    r = PageRank(alpha=0.85).fit(g).as_dict()
    assert r["M"] < 0.9


def test_dead_end_leaks_mass_without_fix():
    g = WebGraph.from_file(DATA / "dead_end.txt")
    res = PageRank(alpha=1.0, dead_ends="leak", tol=1e-12, max_iter=5000).fit(g)
    assert res.scores.sum() < 1e-6
    res = PageRank(alpha=0.85, dead_ends="teleport").fit(g)
    assert res.scores.sum() == pytest.approx(1.0)


def test_mass_conserved_with_teleport():
    g = WebGraph.random(50, seed=9, allow_dead_ends=True)
    res = PageRank(alpha=0.85).fit(g)
    assert np.allclose(res.total_mass, 1.0)


@pytest.mark.parametrize("graph", [
    WebGraph.from_file(DATA / "universite_sitesi.txt"),
    WebGraph.random(80, seed=2),
    WebGraph.scale_free(100, seed=4),
])
def test_hits_matches_networkx(graph):
    res = HITS(tol=1e-13, max_iter=10000).fit(graph)
    h_ref, a_ref = nx.hits(to_nx(graph), max_iter=10000, tol=1e-14, normalized=True)
    h = res.hubs / res.hubs.sum()      # NetworkX L1 normalize eder
    a = res.authorities / res.authorities.sum()
    for i, n in enumerate(graph.nodes):
        assert h[i] == pytest.approx(h_ref[n], abs=1e-6)
        assert a[i] == pytest.approx(a_ref[n], abs=1e-6)
    assert np.linalg.norm(res.hubs) == pytest.approx(1.0)


def test_graph_detects_traps_and_dead_ends():
    g = WebGraph.from_file(DATA / "universite_sitesi.txt")
    assert g.dead_ends == ["pdf_yonetmelik"]
    assert ["galeri1", "galeri2"] in g.spider_traps()
    assert WebGraph.from_file(DATA / "spider_trap.txt").spider_traps() == [["M"]]
    # Güçlü bağlı grafiğin tamamı kapan sayılmaz
    assert WebGraph.from_file(DATA / "ornek_web.txt").spider_traps() == []
    assert WebGraph.random(50, seed=1).spider_traps() == []


def test_invalid_inputs():
    with pytest.raises(ValueError):
        PageRank(alpha=1.5)
    with pytest.raises(ValueError):
        WebGraph.from_edges([("a", "b")], nodes=["a"])
