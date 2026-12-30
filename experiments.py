"""Araştırma & Deney betiği.

Üretilen çıktılar:
    figures/*.png          -- rapordaki tüm grafikler
    results/sonuclar.json  -- sayısal sonuçlar

Deneyler:
    D1  Spider Trap etkisi ve teleportation ile çözümü (3 sayfalık örnek)
    D2  Dead End etkisi (kütle sızıntısı) ve çözüm stratejileri
    D3  α ∈ {0.50, 0.85, 0.99} için yakınsama hızı (büyük grafik)
    D4  Büyük grafikte örümcek kapanının topladığı skor payı ↔ α
    D5  HITS: hub/authority skorları, yakınsama ve PageRank ile karşılaştırma
    D6  İstatistiksel tekrar: 10 farklı rastgele grafikte ortalama ± std,
        %95 güven aralığı, eşleştirilmiş t-testi ve Wilcoxon testi

Çalıştırma:  python experiments.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from linkanalysis import HITS, PageRank, WebGraph  # noqa: E402

ROOT = Path(__file__).resolve().parent

# Windows konsolunda Türkçe karakter ve α gibi sembollerin hatasız yazdırılması için
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FIG = ROOT / "figures"
RES = ROOT / "results"
DATA = ROOT / "data"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3,
})
COLORS = {"Y": "#2a6fdb", "A": "#e08a1e", "M": "#c23b3b"}
ALPHA_COLORS = {0.50: "#2a9d8f", 0.85: "#2a6fdb", 0.99: "#c23b3b"}
results: dict = {}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}")


def kendall_tau(x: np.ndarray, y: np.ndarray, decimals: int = 9) -> float:
    """Kendall τ-b sıra korelasyonu (eşitlikleri dikkate alır, O(n²)).

    Sayısal gürültünün eşit skorlu sayfaları rastgele sıralamaması için
    skorlar önce yuvarlanır.
    """
    x = np.round(x / x.max(), decimals)
    y = np.round(y / y.max(), decimals)
    n = len(x)
    s, tx, ty = 0, 0, 0
    for i in range(n):
        dx = np.sign(x[i] - x[i + 1:])
        dy = np.sign(y[i] - y[i + 1:])
        s += int((dx * dy).sum())
        tx += int((dx != 0).sum())
        ty += int((dy != 0).sum())
    return s / np.sqrt(tx * ty) if tx and ty else float("nan")


# ---------------------------------------------------------------------- #
def d1_spider_trap() -> None:
    print("D1: Spider Trap")
    g = WebGraph.from_file(DATA / "spider_trap.txt")
    no_tp = PageRank(alpha=1.0, tol=1e-10, max_iter=5000).fit(g)
    tp = PageRank(alpha=0.85, tol=1e-10).fit(g)
    exact = np.linalg.solve(  # (I - αMᵀ) r = (1-α)/N · 1
        np.eye(3) - 0.85 * PageRank.transition_matrix(g).T, np.full(3, 0.15 / 3))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, res, title in [
        (axes[0], no_tp, "Teleportation yok (α = 1.0)"),
        (axes[1], tp, "Teleportation var (α = 0.85)"),
    ]:
        k = min(len(res.history), 40)
        for i, n in enumerate(g.nodes):
            ax.plot(range(k), res.history[:k, i], marker="o", ms=3,
                    color=COLORS[n], label=f"{n}  (son: {res.scores[i]:.3f})")
        ax.set_title(title)
        ax.set_xlabel("İterasyon")
        ax.legend()
    axes[0].set_ylabel("PageRank skoru")
    fig.suptitle("Örümcek kapanı (M → M): teleportation olmadan M tüm skoru emer", y=1.02)
    save(fig, "d1_spider_trap.png")

    results["D1_spider_trap"] = {
        "alpha_1.0": {**no_tp.as_dict(), "iterasyon": no_tp.iterations},
        "alpha_0.85": {**tp.as_dict(), "iterasyon": tp.iterations},
        "alpha_0.85_analitik": dict(zip(g.nodes, exact.round(6).tolist())),
    }


# ---------------------------------------------------------------------- #
def d2_dead_end() -> None:
    print("D2: Dead End")
    g = WebGraph.from_file(DATA / "dead_end.txt")
    runs = {
        "Düzeltme yok (α=1, sızıntı)": PageRank(alpha=1.0, dead_ends="leak", tol=1e-10, max_iter=200).fit(g),
        "α=0.85, sızıntı": PageRank(alpha=0.85, dead_ends="leak", tol=1e-10).fit(g),
        "α=0.85, yeniden normalize": PageRank(alpha=0.85, dead_ends="renormalize", tol=1e-10).fit(g),
        "α=0.85, ölü yoldan ışınlan": PageRank(alpha=0.85, dead_ends="teleport", tol=1e-10).fit(g),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    styles = ["-", "--", "-.", ":"]
    for (label, res), ls in zip(runs.items(), styles):
        k = min(len(res.total_mass), 40)
        axes[0].plot(range(k), res.total_mass[:k], ls, lw=2, label=label)
    axes[0].set_xlabel("İterasyon")
    axes[0].set_ylabel("Toplam olasılık kütlesi  Σ r")
    axes[0].set_title("Kütle sızıntısı")
    axes[0].legend(fontsize=8)

    labels = list(runs)
    x = np.arange(len(g.nodes))
    w = 0.2
    for j, label in enumerate(labels):
        axes[1].bar(x + (j - 1.5) * w, runs[label].scores, w, label=label)
    axes[1].set_xticks(x, g.nodes)
    axes[1].set_ylabel("Son PageRank skoru")
    axes[1].set_title("Stratejilere göre son skorlar")
    axes[1].legend(fontsize=7)
    fig.suptitle("Ölü yol (M'nin çıkış bağlantısı yok): skorlar 0'a sızar", y=1.02)
    save(fig, "d2_dead_end.png")

    results["D2_dead_end"] = {
        label: {**res.as_dict(), "toplam_kutle": round(float(res.scores.sum()), 6),
                "iterasyon": res.iterations}
        for label, res in runs.items()
    }


# ---------------------------------------------------------------------- #
def d3_convergence() -> None:
    print("D3: α ve yakınsama hızı")
    base = WebGraph.random(2000, avg_out_degree=5, seed=11)
    trapped = base.with_spider_trap(size=3, n_sources=5, seed=1, prefix="T1_")
    trapped = trapped.with_spider_trap(size=4, n_sources=5, seed=2, prefix="T2_")
    graphs = {
        "Güçlü bağlı rastgele grafik (N=2000)": base,
        "Aynı grafik + 2 örümcek kapanı (N=2007)": trapped,
    }
    alphas = [0.50, 0.85, 0.99]
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (gname, g) in zip(axes, graphs.items()):
        out[gname] = {}
        ref = PageRank(alpha=0.85, tol=1e-8, max_iter=10000).fit(g).scores
        for a in alphas:
            t0 = time.perf_counter()
            res = PageRank(alpha=a, tol=1e-8, max_iter=10000).fit(g)
            dt = time.perf_counter() - t0
            ax.semilogy(range(1, res.iterations + 1), res.residuals,
                        color=ALPHA_COLORS[a], lw=2, label=f"α = {a:.2f}  ({res.iterations} it.)")
            k = np.arange(1, res.iterations + 1)
            ax.semilogy(k, res.residuals[0] * a ** (k - 1), color=ALPHA_COLORS[a],
                        lw=1, ls=":", alpha=0.8)
            out[gname][f"{a:.2f}"] = {
                "iterasyon": res.iterations,
                "sure_ms": round(dt * 1000, 1),
                "teorik_iterasyon_ust_sinir": int(np.ceil(np.log(1e-8 / 2) / np.log(a))),
                "kendall_tau_vs_0.85": round(kendall_tau(res.scores, ref), 4),
                "ilk10_ortak_vs_0.85": len(
                    set(np.argsort(-res.scores)[:10]) & set(np.argsort(-ref)[:10])),
            }
        ax.axhline(1e-8, color="gray", lw=0.8, ls="--")
        ax.set_title(gname)
        ax.set_xlabel("İterasyon")
        ax.legend(title="düz: gözlenen, noktalı: αᵏ sınırı", fontsize=8, title_fontsize=8)
    axes[0].set_ylabel("‖r(t+1) − r(t)‖₁  (log ölçek)")
    fig.suptitle("Sönümleme faktörü α ve yakınsama hızı (eşik 1e-8)", y=1.02)
    save(fig, "d3_alpha_yakinsama.png")

    # Ayrıntılı tarama: α'ya karşı iterasyon sayısı (iki grafik için)
    sweep = np.round(np.arange(0.05, 1.0, 0.05).tolist() + [0.97, 0.99], 2)
    theory = [np.ceil(np.log(1e-8 / 2) / np.log(a)) for a in sweep]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    out["tarama"] = {}
    for (gname, g), mk in zip(graphs.items(), ["o-", "s-"]):
        its = [PageRank(alpha=a, tol=1e-8, max_iter=10000).fit(g).iterations for a in sweep]
        ax.plot(sweep, its, mk, lw=2, ms=4, label=gname)
        out["tarama"][gname] = {f"{a:.2f}": i for a, i in zip(sweep, its)}
    ax.plot(sweep, theory, "--", color="gray", label="Teorik üst sınır  ⌈log(ε/2) / log α⌉")
    for a in alphas:
        ax.axvline(a, color=ALPHA_COLORS[a], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("α (sönümleme faktörü)")
    ax.set_ylabel("Yakınsama için iterasyon sayısı (log)")
    ax.set_title("α → 1 iken iterasyon sayısı: sınırın ne kadar sıkı olduğu grafiğe bağlı")
    ax.legend(fontsize=8)
    save(fig, "d3_alpha_tarama.png")

    # İkinci özdeğer |λ₂(G)| — yakınsama hızını belirleyen gerçek büyüklük
    out["lambda2"] = {}
    for gname, g in graphs.items():
        out["lambda2"][gname] = {}
        for a in alphas:
            ev = np.sort(np.abs(np.linalg.eigvals(PageRank(alpha=a).google_matrix(g).T)))[::-1]
            out["lambda2"][gname][f"{a:.2f}"] = round(float(ev[1]), 4)
    results["D3_yakinsama"] = out


# ---------------------------------------------------------------------- #
def d4_trap_vs_alpha() -> None:
    print("D4: Büyük grafikte örümcek kapanı payı")
    base = WebGraph.random(500, avg_out_degree=5, seed=21)
    n = base.n
    g = base.with_spider_trap(size=2, n_sources=5, seed=0)  # 5 sayfa tuzağa bağlantı verir

    alphas = np.round(np.arange(0.5, 1.0001, 0.025), 3)
    share, top_rank = [], []
    for a in alphas:
        r = PageRank(alpha=float(a), tol=1e-10, max_iter=20000).fit(g).scores
        share.append(r[n] + r[n + 1])
        top_rank.append(int(np.where(np.argsort(-r) == n)[0][0]) + 1)
    fair = 2 / g.n

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(alphas, np.array(share) * 100, "o-", color="#c23b3b", lw=2)
    ax.axhline(fair * 100, color="gray", ls="--", label=f"Adil pay (2/N = %{fair * 100:.2f})")
    for a in (0.50, 0.85, 0.99):
        ax.axvline(a, color=ALPHA_COLORS[a], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("α")
    ax.set_ylabel("Tuzağın toplam PageRank payı (%, log)")
    ax.set_title("502 sayfalık grafikte 2 sayfalık örümcek kapanı")
    ax.legend()
    save(fig, "d4_tuzak_payi.png")

    keep = {"0.500", "0.850", "0.900", "0.950", "0.975", "1.000"}
    idx = {f"{a:.3f}": i for i, a in enumerate(alphas)}
    results["D4_tuzak_payi"] = {
        "dugum_sayisi": g.n,
        "adil_pay": round(fair, 5),
        "pay": {k: round(float(share[i]), 5) for k, i in idx.items() if k in keep},
        "tuzak1_sirasi": {k: top_rank[i] for k, i in idx.items() if k in keep},
    }


# ---------------------------------------------------------------------- #
def d5_hits() -> None:
    print("D5: HITS")
    g = WebGraph.from_file(DATA / "universite_sitesi.txt")
    h = HITS(tol=1e-10).fit(g)
    pr = PageRank(alpha=0.85, tol=1e-10).fit(g)

    order = np.argsort(-h.authorities)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    y = np.arange(g.n)
    names = [g.nodes[i] for i in order]
    axes[0].barh(y - 0.27, h.authorities[order], 0.27, label="Authority (HITS)", color="#2a6fdb")
    axes[0].barh(y, h.hubs[order], 0.27, label="Hub (HITS)", color="#e08a1e")
    axes[0].barh(y + 0.27, pr.scores[order] / np.linalg.norm(pr.scores), 0.27,
                 label="PageRank (L2 ölçekli)", color="#7a7a7a")
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Skor (birim norm)")
    axes[0].set_title("Üniversite sitesi: HITS ve PageRank")
    axes[0].legend(fontsize=8)

    k = min(len(h.authority_history), 30)
    for i in order[:5]:
        axes[1].plot(range(k), h.authority_history[:k, i], lw=2, label=f"{g.nodes[i]} (authority)")
    axes[1].set_xlabel("İterasyon")
    axes[1].set_ylabel("Authority skoru")
    axes[1].set_title(f"HITS yakınsaması ({h.iterations} iterasyon)")
    axes[1].legend(fontsize=8, loc="center right")
    save(fig, "d5_hits.png")

    # Büyük grafikte HITS ve PageRank yakınsama karşılaştırması
    big = WebGraph.scale_free(2000, m=3, seed=11)
    hb = HITS(tol=1e-8, max_iter=5000).fit(big)
    pb = PageRank(alpha=0.85, tol=1e-8).fit(big)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(pb.residuals, lw=2, label=f"PageRank α=0.85 ({pb.iterations} it.)")
    ax.semilogy(hb.residuals, lw=2, label=f"HITS ({hb.iterations} it.)")
    ax.set_xlabel("İterasyon")
    ax.set_ylabel("L1 fark (log)")
    ax.set_title("Ölçekten bağımsız grafik (N=2000)")
    ax.legend()
    save(fig, "d5_hits_vs_pagerank.png")

    # Özvektör doğrulaması: authority = AᵀA'nın baskın özvektörü
    w, v = np.linalg.eigh(g.adjacency.T @ g.adjacency)
    ev = np.abs(v[:, -1])
    results["D5_hits"] = {
        "iterasyon": h.iterations,
        "authority": {g.nodes[i]: round(float(h.authorities[i]), 4) for i in order},
        "hub": {n: round(float(s), 4) for n, s in h.top_hubs(g.n)},
        "pagerank": {n: round(s, 4) for n, s in pr.ranking()},
        "ozvektor_max_fark": float(np.abs(ev - h.authorities).max()),
        "ozdeger_orani_l2_l1": round(float(w[-2] / w[-1]), 4),
        "buyuk_grafik": {"hits_iterasyon": hb.iterations, "pagerank_iterasyon": pb.iterations,
                         "kendall_tau_authority_pagerank": round(
                             kendall_tau(hb.authorities, pb.scores), 4)},
    }


# ---------------------------------------------------------------------- #
def d6_istatistik(tekrar: int = 10, n: int = 1000) -> None:
    """D3 ve D4'ün bulgularını tek bir grafiğe bağlı kalmadan doğrular.

    Her tohum için n sayfalık yeni bir rastgele grafik üretilir; aynı grafiğin
    iki örümcek kapanı eklenmiş hali ile eşleştirilmiş (paired) karşılaştırma yapılır.
    """
    print(f"D6: İstatistiksel tekrar ({tekrar} grafik)")
    alphas = [0.50, 0.85, 0.99]
    its = {"base": {a: [] for a in alphas}, "trap": {a: [] for a in alphas}}
    share = {a: [] for a in alphas}
    for seed in range(tekrar):
        base = WebGraph.random(n, avg_out_degree=5, seed=100 + seed)
        trap = base.with_spider_trap(3, 5, seed=seed, prefix="T1_")
        trap = trap.with_spider_trap(4, 5, seed=seed + 50, prefix="T2_")
        for a in alphas:
            its["base"][a].append(PageRank(alpha=a, tol=1e-8, max_iter=10000).fit(base).iterations)
            r = PageRank(alpha=a, tol=1e-8, max_iter=10000).fit(trap)
            its["trap"][a].append(r.iterations)
            share[a].append(float(r.scores[n:].sum()))

    def ozet(x):
        x = np.asarray(x, float)
        m, sd = x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x))
        return {"ortalama": round(m, 2), "std": round(sd, 2),
                "ga95": [round(m - half, 2), round(m + half, 2)]}

    out: dict = {"tekrar": tekrar, "dugum": n, "iterasyon": {}, "tuzak_payi": {}, "testler": {}}
    for a in alphas:
        k = f"{a:.2f}"
        out["iterasyon"][k] = {"kapansiz": ozet(its["base"][a]), "kapanli": ozet(its["trap"][a])}
        out["tuzak_payi"][k] = ozet(np.array(share[a]) * 100)
        t = stats.ttest_rel(its["trap"][a], its["base"][a])
        w = stats.wilcoxon(its["trap"][a], its["base"][a])
        out["testler"][k] = {"paired_t": round(float(t.statistic), 2), "t_p": float(f"{t.pvalue:.2e}"),
                             "wilcoxon_p": float(f"{w.pvalue:.2e}")}
    # α'lar arasında: kapanlı grafikte 0.85 vs 0.99
    t = stats.ttest_rel(its["trap"][0.99], its["trap"][0.85])
    out["testler"]["kapanli_0.99_vs_0.85"] = {"paired_t": round(float(t.statistic), 2),
                                              "t_p": float(f"{t.pvalue:.2e}")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(alphas))
    w = 0.36
    for j, (key, label, col) in enumerate([("base", "Kapansız", "#7a7a7a"),
                                            ("trap", "+ 2 örümcek kapanı", "#c23b3b")]):
        m = [np.mean(its[key][a]) for a in alphas]
        e = [stats.t.ppf(0.975, tekrar - 1) * np.std(its[key][a], ddof=1) / np.sqrt(tekrar)
             for a in alphas]
        axes[0].bar(x + (j - 0.5) * w, m, w, yerr=e, capsize=4, color=col, label=label)
        for xi, mi in zip(x + (j - 0.5) * w, m):
            axes[0].text(xi, mi * 1.15, f"{mi:.0f}", ha="center", fontsize=9)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, [f"α = {a:.2f}" for a in alphas])
    axes[0].set_ylabel("Yakınsama iterasyonu (log)")
    axes[0].set_title(f"Ortalama ± %95 GA, {tekrar} grafik (N={n})")
    axes[0].legend()

    m = [np.mean(share[a]) * 100 for a in alphas]
    e = [stats.t.ppf(0.975, tekrar - 1) * np.std(np.array(share[a]) * 100, ddof=1) / np.sqrt(tekrar)
         for a in alphas]
    axes[1].bar(x, m, 0.5, yerr=e, capsize=4, color=[ALPHA_COLORS[a] for a in alphas])
    axes[1].axhline(7 / (n + 7) * 100, color="gray", ls="--", label="Adil pay (7/N)")
    for xi, mi in zip(x, m):
        axes[1].text(xi + 0.28, mi, f"%{mi:.1f}", ha="left", va="center", fontsize=9)
    axes[1].set_xticks(x, [f"α = {a:.2f}" for a in alphas])
    axes[1].set_ylabel("Kapanların toplam PageRank payı (%)")
    axes[1].set_title("7 tuzak sayfasının topladığı skor")
    axes[1].legend()
    save(fig, "d6_istatistik.png")
    results["D6_istatistik"] = out


def run_all() -> None:
    for fn in (d1_spider_trap, d2_dead_end, d3_convergence, d4_trap_vs_alpha, d5_hits,
               d6_istatistik):
        fn()
    (RES / "sonuclar.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Sonuçlar: results/sonuclar.json")


if __name__ == "__main__":
    run_all()
