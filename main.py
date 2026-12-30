"""Ana çalıştırma dosyası.

    python main.py              # Örnek grafiklerde demo + tüm deneyler (grafikler ve sonuçlar üretilir)
    python main.py --demo       # Yalnızca örnek grafiklerde PageRank / HITS sonuçları
    python main.py --deney      # Yalnızca deneyler (figures/ ve results/ klasörleri)

Web arayüzü için:  streamlit run app.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Windows konsolunda Türkçe karakter ve α gibi sembollerin hatasız yazdırılması için
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DATA = ROOT / "data"

ORNEKLER = [
    ("Temel örnek (Y, A, M)", "ornek_web.txt", 0.85),
    ("Spider trap, teleportation yok", "spider_trap.txt", 1.0),
    ("Spider trap, α = 0.85", "spider_trap.txt", 0.85),
    ("Dead end, düzeltme yok", "dead_end.txt", 1.0),
    ("Üniversite sitesi (11 sayfa)", "universite_sitesi.txt", 0.85),
]


def demo() -> None:
    from linkanalysis import HITS, PageRank, WebGraph

    for baslik, dosya, alpha in ORNEKLER:
        g = WebGraph.from_file(DATA / dosya)
        strateji = "leak" if (alpha == 1.0 and g.dead_ends) else "teleport"
        pr = PageRank(alpha=alpha, dead_ends=strateji).fit(g)
        h = HITS().fit(g)
        print("=" * 64)
        print(f"{baslik}  [{dosya}, α = {alpha}]")
        print(f"  {g.summary()}")
        print(f"  PageRank: {pr.iterations} iterasyon, toplam skor = {pr.scores.sum():.4f}")
        for ad, s in pr.ranking(5):
            print(f"     {ad:<16} {s:.4f}")
        print(f"  HITS: {h.iterations} iterasyon | en iyi authority: "
              f"{h.top_authorities(1)[0][0]}, en iyi hub: {h.top_hubs(1)[0][0]}")
    print("=" * 64)


def deney() -> None:
    import experiments

    t0 = time.perf_counter()
    experiments.run_all()
    print(f"Deneyler {time.perf_counter() - t0:.1f} sn sürdü.")
    print(f"Grafikler: {experiments.FIG.relative_to(ROOT)}/   "
          f"Sayısal sonuçlar: {(experiments.RES / 'sonuclar.json').relative_to(ROOT)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PageRank & HITS Link Analizi projesi")
    p.add_argument("--demo", action="store_true", help="Yalnızca örnek grafik demosu")
    p.add_argument("--deney", action="store_true", help="Yalnızca deneyler")
    args = p.parse_args(argv)
    hepsi = not (args.demo or args.deney)
    if args.demo or hepsi:
        demo()
    if args.deney or hepsi:
        deney()
    return 0


if __name__ == "__main__":
    sys.exit(main())
