"""Link Analizi Simülatörü — Streamlit web arayüzü.

Çalıştırma:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from linkanalysis import HITS, PageRank, WebGraph  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
ORNEKLER = {
    "Üniversite sitesi (11 sayfa, kapan + ölü yol)": "universite_sitesi.txt",
    "Temel örnek (Y, A, M)": "ornek_web.txt",
    "Spider trap örneği": "spider_trap.txt",
    "Dead end örneği": "dead_end.txt",
}
STRATEJILER = {
    "Ölü yoldan ışınlan (Google matrisi)": "teleport",
    "Her adımda yeniden normalize et": "renormalize",
    "Düzeltme yok (skor sızar)": "leak",
}
MAX_CIZIM = 80  # bu sayıdan fazla düğümlü grafikler çizilmez

st.set_page_config(page_title="PageRank & HITS Simülatörü", layout="wide")


# ---------------------------------------------------------------------- #
# Kenar çubuğu: grafik ve parametreler
# ---------------------------------------------------------------------- #
def grafik_sec() -> WebGraph | None:
    st.sidebar.header("1. Web grafiği")
    kaynak = st.sidebar.radio(
        "Grafik kaynağı",
        ["Örnek grafik", "Rastgele grafik", "Ölçekten bağımsız grafik", "Kendi kenar listem"],
    )
    try:
        if kaynak == "Örnek grafik":
            secim = st.sidebar.selectbox("Örnek", list(ORNEKLER))
            g = WebGraph.from_file(DATA / ORNEKLER[secim])
        elif kaynak == "Kendi kenar listem":
            metin = st.sidebar.text_area(
                "Her satıra 'kaynak hedef' yazın",
                "A B\nB C\nC A\nC D\nD D",
                height=160,
            )
            kenarlar = []
            for i, satir in enumerate(metin.splitlines(), 1):
                p = satir.split("#", 1)[0].split()
                if not p:
                    continue
                if len(p) != 2:
                    st.sidebar.error(f"{i}. satır hatalı: '{satir}'")
                    return None
                kenarlar.append((p[0], p[1]))
            if not kenarlar:
                st.sidebar.warning("En az bir kenar girin.")
                return None
            g = WebGraph.from_edges(kenarlar)
        else:
            n = st.sidebar.slider("Sayfa sayısı (N)", 10, 500, 40, step=10)
            seed = st.sidebar.number_input("Rastgele tohum", 0, 10_000, 42)
            if kaynak == "Rastgele grafik":
                d = st.sidebar.slider("Ortalama çıkış bağlantısı", 1.0, 10.0, 3.0, 0.5)
                g = WebGraph.random(n, avg_out_degree=d, seed=int(seed))
            else:
                g = WebGraph.scale_free(n, m=2, seed=int(seed))
        if kaynak != "Örnek grafik" and st.sidebar.checkbox("Örümcek kapanı ekle"):
            boyut = st.sidebar.slider("Kapan sayfa sayısı", 1, 5, 2)
            kaynak_sayisi = st.sidebar.slider("Kapana bağlantı veren sayfa", 1, 10, 3)
            g = g.with_spider_trap(boyut, kaynak_sayisi, seed=0)
        return g
    except ValueError as exc:
        st.sidebar.error(f"Grafik oluşturulamadı: {exc}")
        return None


def parametreler() -> dict:
    st.sidebar.header("2. PageRank parametreleri")
    alpha = st.sidebar.slider("Sönümleme faktörü α", 0.0, 1.0, 0.85, 0.01,
                              help="α = 1 teleportation'ı kapatır.")
    strateji = st.sidebar.selectbox("Ölü yol stratejisi", list(STRATEJILER))
    tol = 10.0 ** st.sidebar.slider("Yakınsama eşiği (10^x)", -12, -4, -8)
    return {"alpha": alpha, "dead_ends": STRATEJILER[strateji], "tol": tol}


# ---------------------------------------------------------------------- #
# Çizimler
# ---------------------------------------------------------------------- #
def ciz_grafik(g: WebGraph, skor: np.ndarray, baslik: str):
    d = nx.DiGraph()
    d.add_nodes_from(g.nodes)
    d.add_edges_from(g.edges())
    if g.n <= 15:
        pos = nx.kamada_kawai_layout(d.to_undirected()) if g.n > 1 else {g.nodes[0]: (0, 0)}
    else:
        # Büyük grafiklerde düğümleri birbirinden uzaklaştıran yay (spring) yerleşimi
        pos = nx.spring_layout(d.to_undirected(), k=2.2 / np.sqrt(g.n), iterations=300, seed=1)
    tuzak = {n for t in g.spider_traps() for n in t}
    olu = set(g.dead_ends)
    renk = ["#c23b3b" if n in tuzak else "#e08a1e" if n in olu else "#2a6fdb" for n in g.nodes]
    # Düğüm alanı skorun karekökü ile büyür; düğüm sayısı arttıkça en büyük boyut küçülür,
    # böylece yüksek skorlu düğümler birbirinin üzerine binmez.
    olcek = min(1.0, 15 / g.n)
    boyut = 120 + 1900 * olcek * np.sqrt(skor / max(skor.max(), 1e-12))
    fig, ax = plt.subplots(figsize=(7, 5) if g.n <= 20 else (9, 7))
    nx.draw_networkx_edges(d, pos, ax=ax, alpha=0.35, arrowsize=12,
                           connectionstyle="arc3,rad=0.1", node_size=boyut)
    nx.draw_networkx_nodes(d, pos, ax=ax, node_color=renk, node_size=boyut, alpha=0.9)
    if g.n <= 40:
        nx.draw_networkx_labels(d, pos, ax=ax, font_size=8 if g.n <= 20 else 7)
    ax.set_title(baslik)
    ax.margins(0.15)
    ax.axis("off")
    return fig


def ciz_yakinsama(pr, h, g: WebGraph):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].semilogy(np.maximum(pr.residuals, 1e-16), label=f"PageRank ({pr.iterations} it.)")
    axes[0].semilogy(np.maximum(h.residuals, 1e-16), label=f"HITS ({h.iterations} it.)")
    axes[0].set_xlabel("İterasyon")
    axes[0].set_ylabel("L1 fark (log)")
    axes[0].set_title("Yakınsama")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    k = min(len(pr.history), 60)
    for name, _ in pr.ranking(min(6, g.n)):
        i = g.nodes.index(name)
        axes[1].plot(range(k), pr.history[:k, i], label=name)
    axes[1].set_xlabel("İterasyon")
    axes[1].set_ylabel("PageRank")
    axes[1].set_title("İlk 6 sayfanın skor gelişimi")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# Sayfa
# ---------------------------------------------------------------------- #
st.title("Link Analizi Simülatörü: PageRank ve HITS")
st.caption("Web Arama ve Bağlantı Analizi")

g = grafik_sec()
prm = parametreler()
if g is None:
    st.info("Soldaki menüden geçerli bir grafik seçin.")
    st.stop()

pr = PageRank(alpha=prm["alpha"], tol=prm["tol"], max_iter=20000,
              dead_ends=prm["dead_ends"]).fit(g)
h = HITS(tol=prm["tol"], max_iter=20000).fit(g)

c = st.columns(5)
c[0].metric("Sayfa", g.n)
c[1].metric("Bağlantı", g.edge_count())
c[2].metric("Ölü yol", len(g.dead_ends))
c[3].metric("Örümcek kapanı", len(g.spider_traps()))
c[4].metric("Toplam PageRank", f"{pr.scores.sum():.4f}")

if not pr.converged:
    st.warning(f"PageRank {pr.iterations} iterasyonda yakınsamadı; eşiği büyütmeyi deneyin.")
if g.spider_traps() and prm["alpha"] == 1.0:
    st.error("α = 1 iken teleportation kapalı: örümcek kapanı skorun tamamını emecek.")
if g.dead_ends and prm["dead_ends"] == "leak":
    st.error("Ölü yol düzeltmesi kapalı: toplam skor 1'in altına sızıyor.")

sek = st.tabs(["Grafik ve PageRank", "HITS", "Yakınsama", "Adım adım", "α karşılaştırması"])

with sek[0]:
    sol, sag = st.columns([3, 2])
    with sol:
        if g.n <= MAX_CIZIM:
            st.pyplot(ciz_grafik(g, pr.scores, "Düğüm boyutu = PageRank"))
            st.caption("Mavi: normal sayfa · Turuncu: ölü yol · Kırmızı: örümcek kapanı")
        else:
            st.info(f"{g.n} sayfalık grafik çizim için çok büyük ({MAX_CIZIM} sayfaya kadar çizilir).")
    with sag:
        df = pd.DataFrame(pr.ranking(), columns=["Sayfa", "PageRank"])
        df.index = df.index + 1
        st.dataframe(df.style.format({"PageRank": "{:.6f}"}), height=420)
        st.caption(f"{pr.iterations} iterasyon · α = {prm['alpha']:.2f}")

with sek[1]:
    df = pd.DataFrame({"Sayfa": g.nodes, "Authority": h.authorities, "Hub": h.hubs,
                       "PageRank": pr.scores}).sort_values("Authority", ascending=False)
    df.index = range(1, g.n + 1)
    a, b = st.columns([3, 2])
    with a:
        st.dataframe(df.style.format({"Authority": "{:.4f}", "Hub": "{:.4f}", "PageRank": "{:.4f}"}), height=420)
    with b:
        st.markdown(f"**En iyi authority:** {h.top_authorities(1)[0][0]}")
        st.markdown(f"**En iyi hub:** {h.top_hubs(1)[0][0]}")
        st.markdown(f"HITS {h.iterations} iterasyonda yakınsadı. Vektörler her adımda birim "
                    "L2 normuna ölçeklenir.")

with sek[2]:
    st.pyplot(ciz_yakinsama(pr, h, g))

with sek[3]:
    adim = st.slider("Gösterilecek iterasyon sayısı", 1, min(50, len(pr.history) - 1),
                     min(8, len(pr.history) - 1))
    goster = g.nodes[:25]
    df = pd.DataFrame(pr.history[: adim + 1, : len(goster)], columns=goster)
    df.insert(0, "Toplam", pr.history[: adim + 1].sum(axis=1))
    df.index.name = "Adım"
    st.dataframe(df.style.format("{:.4f}"))
    if g.n > 25:
        st.caption("İlk 25 sayfa gösteriliyor.")

with sek[4]:
    satirlar = []
    for a in (0.50, 0.85, 0.99):
        r = PageRank(alpha=a, tol=prm["tol"], max_iter=20000, dead_ends=prm["dead_ends"]).fit(g)
        satirlar.append({
            "α": a, "İterasyon": r.iterations,
            "İlk 3 sayfa": ", ".join(n for n, _ in r.ranking(3)),
            "Kapanların payı": sum(r.as_dict()[n] for t in g.spider_traps() for n in t),
        })
    st.dataframe(pd.DataFrame(satirlar).style.format({"α": "{:.2f}", "Kapanların payı": "{:.2%}"}), hide_index=True)
    st.caption("α büyüdükçe yakınsama yavaşlar ve örümcek kapanlarının payı artar.")
