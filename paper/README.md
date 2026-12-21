# DS 581 paper (IEEE conference, 2 sütun)

Overleaf'e yükleme: bu `paper/` klasörünü zip'leyip Overleaf → *New Project* → *Upload Project*.
Ana dosya `main.tex`, derleyici **pdfLaTeX**. `IEEEtran.cls` Overleaf'te hazır gelir.

| Dosya | İçerik |
|---|---|
| `main.tex` | Makale metni (abstract, intro, dataset & EDA, methodology, results & discussion, conclusion & future work) |
| `references.bib` | Kaynakça (IEEEtran stili) |
| `figures/*.pdf` | Matplotlib figürleri (vektör) |
| `scripts/make_figures.py` | Figürleri repodaki `outputs/` dosyalarından yeniden üretir |

Final ağaç ve pipeline şeması `main.tex` içinde TikZ/forest ile çizildi.

Figürleri yeniden üretmek için (repo kökünden):

```bash
python paper/scripts/make_figures.py
```

Script önce final modelin (CART-Gini, ccp_alpha 0.0015) development OOF ve holdout skorlarını
split v2 üzerinde yeniden hesaplar (aynı sabit model; yeni bir karar verilmez; holdout ROC-AUC 0.595
ile birebir aynı çıkar), sonra PDF'leri `paper/figures/` altına yazar.

Bütün sayılar `experiments/results/*.md` raporlarından ve `outputs/` altındaki CSV'lerden alındı.
