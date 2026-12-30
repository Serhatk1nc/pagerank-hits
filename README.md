# Web Arama ve Bağlantı Analizi: PageRank ve HITS

Bu proje, web sayfalarının popülerlik (PageRank), merkez (hub) ve otorite (authority) değerlerini
hesaplayan PageRank ve HITS algoritmalarını, hazır bir link analizi kütüphanesi kullanmadan Python ve
NumPy ile sıfırdan uygular. Spider trap (örümcek kapanı) ve dead end (ölü yol) durumlarının PageRank'i
nasıl bozduğunu ve sönümleme faktörü α'nın (0.50, 0.85, 0.99) yakınsama hızına etkisini deneylerle
gösterir. Sonuçlar komut satırı simülatörü ve Streamlit web arayüzü ile incelenebilir.

| Öğrenci No | Ad Soyad | Rol |
| --- | --- | --- |
| 2309011124 | Serhat Kılınç | Bireysel proje, tüm modüllerin sorumlusu |

**Kategori:** Anlamsal Arama ve Bağlantı Analizi

## Ön Koşullar

- **Python:** `3.10` veya üzeri (3.10, 3.11, 3.12, 3.13 ve 3.14 ile test edilmiştir)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek Sistem Bağımlılıkları:** Yok

## Kurulum

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/Serhatk1nc/pagerank-hits.git
   ```
   Proje dizinine girin:
   ```bash
   cd pagerank-hits
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python -m venv .venv
   ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```
   - **Windows (Komut İstemi / cmd):**
     ```bash
     .venv\Scripts\activate
     ```

   PowerShell "running scripts is disabled" hatası verirse önce şu komutu çalıştırın:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

3. Gerekli Python paketlerini yükleyin. Önce pip'i güncelleyin (isteğe bağlı):
   ```bash
   python -m pip install --upgrade pip
   ```
   Ardından bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   ```

4. Ortam değişkenleri: **Gerekmez.** Proje API anahtarı, şifre veya ortam değişkeni kullanmaz.
   `.env.example` dosyası yalnızca bu bilgiyi belgelemek için bulunur; bu adım atlanabilir.

## Veri ve Model Hazırlığı

**Gerekmez.** Örnek web grafikleri depodaki `data/` klasöründe hazırdır (her satırında
`kaynak hedef` bulunan kenar listesi dosyaları). Büyük sentetik grafikler (rastgele ve ölçekten
bağımsız) çalışma sırasında kod içinde üretilir. İndirilecek veri seti veya eğitilmiş model yoktur.

## Çalıştırma

Ana programı başlatmak için:

```bash
python main.py
```

Beklenen çıktı:
- Önce 5 örnek grafiğin PageRank ve HITS sonuçları konsola yazılır. Örneğin spider trap grafiğinde
  α = 1.0 iken `M 1.0000`, α = 0.85 iken `M 0.6926` görünür.
- Ardından D1–D6 deneyleri çalışır (yaklaşık 30–40 saniye). Grafikler `figures/` klasörüne,
  sayısal sonuçlar `results/sonuclar.json` dosyasına kaydedilir. Son satırda
  `Deneyler ... sn sürdü.` yazar.

Yalnızca örnek grafik sonuçlarını görmek için (birkaç saniye):

```bash
python main.py --demo
```

Yalnızca deneyleri çalıştırmak için:

```bash
python main.py --deney
```

### Web arayüzü

```bash
streamlit run app.py
```

Beklenen çıktı: Konsolda `Local URL: http://localhost:8501` yazar. Bu adres tarayıcıda açılır.
Arayüzde grafik seçimi (örnek, rastgele, ölçekten bağımsız veya kendi kenar listeniz), α ve ölü yol
stratejisi ayarları, grafik çizimi, PageRank ve HITS tabloları, yakınsama grafikleri, adım adım
iterasyon tablosu ve α karşılaştırması bulunur. Kapatmak için konsolda `Ctrl + C` kullanılır.

### Komut satırı simülatörü

Üniversite sitesi örneği:

```bash
python simulator.py data/universite_sitesi.txt
```

Spider trap, teleportation kapalı, ilk iterasyonlar adım adım:

```bash
python simulator.py data/spider_trap.txt --alpha 1.0 --adim
```

Dead end, düzeltme kapalı (toplam skor 0'a sızar):

```bash
python simulator.py data/dead_end.txt --alpha 1.0 --dead-ends leak
```

200 sayfalık rastgele grafik, α = 0.99:

```bash
python simulator.py --random 200 --alpha 0.99 --top 10
```

Tüm seçenekler:

```bash
python simulator.py --help
```

### Testler

```bash
python -m pytest tests -q
```

Beklenen çıktı: `28 passed`. Testler sonuçları NetworkX referans uygulamasıyla karşılaştırır.

## Proje Yapısı

```text
pagerank-hits/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── main.py                  Ana çalıştırma dosyası (demo + deneyler)
├── app.py                   Streamlit web arayüzü
├── simulator.py             Komut satırı simülatörü
├── experiments.py           D1–D6 deneyleri
├── linkanalysis/            Ana paket
│   ├── graph.py             WebGraph: komşuluk matrisi, sentetik grafikler,
│   │                        dead end ve spider trap tespiti
│   ├── pagerank.py          PageRank: power iteration, teleportation
│   └── hits.py              HITS: hub / authority, birim norm güncellemesi
├── tests/                   Birim testleri (NetworkX ile doğrulama)
├── data/                    Örnek web grafikleri (kenar listesi)
├── figures/                 Deney grafikleri (main.py ile yeniden üretilir)
├── results/                 Sayısal deney sonuçları (JSON)
└── .streamlit/              Arayüz ayarları
```

### Modüller ve sorumlular

| Modül | Görevi | Sorumlu |
| --- | --- | --- |
| `linkanalysis/graph.py` | Web grafiği, sentetik grafikler, kapan ve ölü yol tespiti | Serhat Kılınç |
| `linkanalysis/pagerank.py` | PageRank, teleportation, ölü yol stratejileri | Serhat Kılınç |
| `linkanalysis/hits.py` | HITS hub / authority | Serhat Kılınç |
| `experiments.py` | Deneyler ve grafikler | Serhat Kılınç |
| `main.py`, `app.py`, `simulator.py` | Ana program, web arayüzü, komut satırı | Serhat Kılınç |
| `tests/` | Doğrulama testleri | Serhat Kılınç |

### Deneyler ve ana bulgular

| Deney | Konu | Ana bulgu |
| --- | --- | --- |
| D1 | Spider trap | α = 1'de kapan sayfası skorun tamamını (1.000) alır; α = 0.85 ile 0.693'e düşer |
| D2 | Dead end | Düzeltme yokken toplam skor 0'a sızar; ölü yoldan ışınlanma ile 1'de kalır |
| D3 | α ve yakınsama | Kapanlı grafikte α = 0.50 / 0.85 / 0.99 için 18 / 76 / 1207 iterasyon; ikinci özdeğer λ₂ = α |
| D4 | Kapanın skor payı | 502 sayfada 2 sayfalık kapan α = 0.85'te 1. sıraya çıkar |
| D5 | HITS ve PageRank | HITS kapandan etkilenmez; en iyi authority "duyurular", en iyi hub "anasayfa" |
| D6 | 10 tekrarlı istatistik | Kapanlı grafikte α = 0.99 ortalama 1258 ± 18 iterasyon, kapansızda 28 ± 4 (p < 0.001) |

Ayrıntılar teknik proje raporundadır.

## Kaynaklar

1. Page, L., Brin, S., Motwani, R., Winograd, T. (1999). The PageRank Citation Ranking: Bringing Order to the Web. Stanford InfoLab.
2. Kleinberg, J. (1999). Authoritative sources in a hyperlinked environment. Journal of the ACM, 46(5).
3. Haveliwala, T., Kamvar, S. (2003). The Second Eigenvalue of the Google Matrix. Stanford Technical Report.
4. Manning, C. D., Raghavan, P., Schütze, H. (2008). Introduction to Information Retrieval, Bölüm 21.
5. Leskovec, J., Rajaraman, A., Ullman, J. D. (2020). Mining of Massive Datasets, Bölüm 5.
