"""Link Analizi Simülatörü — komut satırı arayüzü.

Örnekler:
    python simulator.py data/ornek_web.txt
    python simulator.py data/spider_trap.txt --alpha 1.0
    python simulator.py data/dead_end.txt --alpha 1.0 --dead-ends leak
    python simulator.py --random 50 --alpha 0.85 --top 10
    python simulator.py data/universite_sitesi.txt --adim --plot sonuc.png
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from linkanalysis import HITS, PageRank, WebGraph

# Windows konsolunda Türkçe karakter ve α gibi sembollerin hatasız yazdırılması için
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PageRank & HITS Link Analizi Simülatörü")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("dosya", nargs="?", help="Kenar listesi dosyası ('kaynak hedef' satırları)")
    src.add_argument("--random", type=int, metavar="N", help="N düğümlü rastgele grafik üret")
    src.add_argument("--scale-free", type=int, metavar="N", help="N düğümlü ölçekten bağımsız grafik üret")
    p.add_argument("--alpha", type=float, default=0.85, help="Sönümleme faktörü (varsayılan 0.85)")
    p.add_argument("--tol", type=float, default=1e-8, help="Yakınsama eşiği (varsayılan 1e-8)")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--dead-ends", choices=["teleport", "leak", "renormalize"], default="teleport",
                   help="Ölü yol stratejisi (varsayılan teleport)")
    p.add_argument("--top", type=int, default=10, help="Gösterilecek ilk k sonuç")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adim", action="store_true", help="İlk iterasyonları adım adım göster")
    p.add_argument("--plot", metavar="PNG", help="Yakınsama grafiğini dosyaya kaydet")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.random:
            graph = WebGraph.random(args.random, seed=args.seed)
        elif args.scale_free:
            graph = WebGraph.scale_free(args.scale_free, seed=args.seed)
        else:
            graph = WebGraph.from_file(args.dosya)
        pr = PageRank(alpha=args.alpha, tol=args.tol, max_iter=args.max_iter,
                      dead_ends=args.dead_ends).fit(graph)
        hits = HITS(tol=args.tol, max_iter=args.max_iter).fit(graph)
    except (OSError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("GRAFİK:", graph.summary())
    print("=" * 60)

    if args.adim:
        show = min(6, len(pr.history))
        print("\nPageRank power iteration (ilk adımlar):")
        header = "adım  " + "  ".join(f"{n[:8]:>8}" for n in graph.nodes[:10])
        print(header)
        for t in range(show):
            row = "  ".join(f"{x:8.4f}" for x in pr.history[t][:10])
            print(f"{t:>4}  {row}")

    status = "yakınsadı" if pr.converged else "YAKINSAMADI"
    print(f"\nPageRank (α={args.alpha}, ölü yol={args.dead_ends}): "
          f"{pr.iterations} iterasyonda {status}, toplam kütle = {pr.scores.sum():.6f}")
    for i, (name, s) in enumerate(pr.ranking(args.top), 1):
        bar = "█" * int(round(s * 50))
        print(f"  {i:>2}. {name:<16} {s:.6f} {bar}")

    status = "yakınsadı" if hits.converged else "YAKINSAMADI"
    print(f"\nHITS: {hits.iterations} iterasyonda {status}")
    print("  En iyi Authority sayfaları:")
    for name, s in hits.top_authorities(min(args.top, 5)):
        print(f"     {name:<16} {s:.6f}")
    print("  En iyi Hub sayfaları:")
    for name, s in hits.top_hubs(min(args.top, 5)):
        print(f"     {name:<16} {s:.6f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].semilogy(np.maximum(pr.residuals, 1e-16), label="PageRank")
        ax[0].semilogy(np.maximum(hits.residuals, 1e-16), label="HITS")
        ax[0].set_xlabel("İterasyon")
        ax[0].set_ylabel("L1 fark (log)")
        ax[0].set_title("Yakınsama")
        ax[0].legend()
        top = [graph.nodes.index(n) for n, _ in pr.ranking(min(8, graph.n))]
        for i in top:
            ax[1].plot(pr.history[:, i], label=graph.nodes[i])
        ax[1].set_xlabel("İterasyon")
        ax[1].set_ylabel("PageRank")
        ax[1].set_title("Skorların gelişimi")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\nGrafik kaydedildi: {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
