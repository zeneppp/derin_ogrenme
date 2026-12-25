# Autoencoder Ön Eğitimi ile Müşteri Kaybı (Churn) Tahmini

FET312 Derin Öğrenme final projesi, GrupZK

**Depo:** <https://github.com/zeneppp/derin_ogrenme>

| Ekip üyesi | Öğrenci no |
|---|---|
| Zeynep Özer | 24040301018 |
| Hatice Kübra Koca | 24040301015 |

## Proje özeti

**Soru:** Müşteri özellikleri üzerinde autoencoder ile ön eğitilen bir sinir ağı, e-ticarette müşteri kaybını sıfırdan eğitilen aynı ağdan daha iyi tahmin eder mi?

- **Model A:** sıfırdan eğitilen, embedding katmanlı MLP (128-64-32)
- **Model B:** aynı ağ, önce autoencoder ile ön eğitilir. Üç senaryo: B1 (yalnızca başlık eğitilir), B2 (son Encoder katmanı + başlık), B3 (bütün ağ)
- **Taban çizgileri:** çoğunluk sınıfı ve lojistik regresyon

**Yanıt:** Bu veride hayır. Testte A 0,878 ± 0,003, B3 0,876 ± 0,002 Macro-F1 aldı; aralarında belirgin fark yok.

## Veri

Veri seti bu depoda `eCommerce-dataset.csv` dosyası olarak bulunur; ayrıca indirmek gerekmez. 50.000 müşteri, 24 özellik ve `Churned` hedefi içerir. Veri seti sentetiktir (Kaggle sayfası): Python ile programla üretilmiştir, gerçek müşteri verisi içermez.

- **Kaynak:** [Ecommerce Customer Behavior Dataset](https://www.kaggle.com/datasets/srisyra02/ecommerce-customer-behavior-dataset), Srimathy Sivanessan, Kaggle
- **Lisans:** veritabanı [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/), içerik [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)

Defterler dosyayı kendi klasörlerinde arar. Dosya orada yoksa (örneğin Colab'da) Defter 1 ve 4 onu `kagglehub` ile Kaggle'dan indirir; Kaggle hesabı gerekmez.

**Model ağırlıkları depoda yoktur** (`.pt` ve `.joblib` dosyaları). İşlenmiş veri (`hazir_veri/` ve `hazir_veri.zip`) de yoktur. Defter 1-3 çalıştırılınca oluşurlar; Defter 4 için önce onları çalıştırın.

## Klasör haritası

```
.
├── README.md, requirements.txt
├── eCommerce-dataset.csv                 veri seti
├── ..._FET312_1.ipynb - _4.ipynb         dört defter
├── metrics.py, models.py                 defterlerin kullandığı ölçüt ve model kodu
├── sure_olc.py, rapor_sekilleri.py       isteğe bağlı betikler
├── rapor_ve_sunum/                       rapor (PDF), sunum (PowerPoint) ve video
└── sonuclar/                             kayıtlı ayar ve sonuç dosyaları (.json, .csv), grafikler (.png)
    └── rapor_sekilleri/                  rapordaki şekiller
```

Defterler ve betikler dosyaları **kendi klasörlerinde** arar ve oraya yazar; `sonuclar/` klasörünü kendiliğinden okumaz.

- **Baştan üretmek için:** Defterleri 1 → 4 sırasıyla çalıştırın. Sonuç dosyaları defterlerin yanında yeniden oluşur.
- **Kayıtlı sonuçları kullanmak için:** `sonuclar/` içindeki gereken dosyaları defterlerin yanına kopyalayın. Gereken dosyalar aşağıdaki tabloda yazar.
- **Defter 4** kayıtlı sonuçlarla da Defter 1-3'ün ürettiği `hazir_veri/`, `.pt` ve `.joblib` dosyalarını ister; bunlar depoda olmadığı için önce Defter 1-3 çalıştırılmalıdır.

## Çalıştırma

### Colab

1. Dört defteri Colab'a yükleyin ve **1 → 2 → 3 → 4** sırasıyla çalıştırın (*Çalışma zamanı → Tümünü çalıştır*). GPU gerekmez.
2. Her defter Colab'da **ayrı bir oturumda** açılır ve önceki defterin dosyalarını görmez. Bir defter bitince ürettiği dosyaları soldaki dosya panelinden indirin, sonraki defterin paneline yükleyin. Hangi dosyaların gerektiği aşağıdaki tabloda ve her defterin başında yazar.
3. Oturum kapanınca Colab'daki dosyalar silinir; indirmeyi unutmayın.

### Kendi bilgisayarınız

```bash
pip install -r requirements.txt
```

Dört defteri aynı klasörde sırayla çalıştırın (Jupyter veya VS Code). Dosyalar aynı klasörde olduğu için taşımaya gerek kalmaz.

## Defterler ve dosyalar

Defter adları `ZeynepOzer_24040301018_HaticeKubraKoca_24040301015_GrupZK_FET312_<no>.ipynb` biçimindedir.

| Defter | Ne yapar? | Gerekenler | Ürettikleri |
|---|---|---|---|
| **1** | Veri hazırlığı, taban çizgileri | `eCommerce-dataset.csv` (yoksa iner) | `hazir_veri/`, `hazir_veri.zip`, `metrics.py`, `baseline_results.json`, `lojistik_regresyon.joblib`, `one_hot_kodlayici.joblib` |
| **2** | Model A ve ek analizi | `hazir_veri.zip`, `metrics.py`, `baseline_results.json` | `models.py`, `model_a_config.json`, `model_a_results.json`, `model_a_denemeler.csv`, `model_a_ek_analiz.json`, `model_a_gecmis_seed*.csv`, `model_a_seed*.pt`, `model_a_ogrenme_egrileri.png` |
| **3** | Autoencoder, B1-B3, az etiket deneyi | Defter 2'nin gerekenleri + `models.py`, `model_a_config.json`, `model_a_results.json` | `model_b_config.json`, `model_b_results.json`, `model_b_denemeler.csv`, `model_b_ek_analiz.json`, `az_etiket_sonuclari.json`, `model_b*_gecmis_seed*.csv`, `model_b*_seed*.pt`, üç `.png` grafik |
| **4** | Tek seferlik test, karşılaştırma, hata analizi | `eCommerce-dataset.csv` (yoksa iner), Defter 1'in dosyaları, `models.py`, `model_a_config.json`, `model_a_results.json`, `model_b_config.json`, `model_b_results.json`, `model_b_denemeler.csv`, A ve B1-B3 `.pt` dosyaları, isteğe bağlı `sureler.json` | `test_tahminleri.csv`, `test_results.json`, `karsilastirma_tablosu.csv`, `grup_sonuclari.csv`, `test_karisiklik_matrisleri.png` |

**Not:** Defter 4 varsayılan olarak test kümesini kendisi ölçer. `sonuclar/test_tahminleri.csv` dosyasını defterin yanına kopyalarsanız yeniden ölçmez, kayıtlı tahminleri okur.

**Yardımcı betikler (isteğe bağlı, defterlerle aynı klasörde çalıştırılır):**

- `python sure_olc.py`: Defter 3'ten sonra. Eğitim sürelerini aynı koşulda ölçer ve `sureler.json` dosyasını yazar.
- `python rapor_sekilleri.py`: Defter 4'ten sonra. Rapordaki şekilleri kayıtlı sonuçlardan, yanında oluşturduğu `rapor_sekilleri/` klasörüne çizer. Defter 1'in ürettiği `hazir_veri/` klasörünü de okur. Şekil 5'i de kayıtlı test sonuçlarından çizer; test kümesini yeniden ölçmez.

## Tohumlar

- Veri bölmesi (%70 / %15 / %15, tabakalı) ve ayar araması: **42**
- Son eğitimler: **42, 43, 44**; sonuçlar ortalama ± standart sapma

Bölmenin satır indeksleri `hazir_veri/splits.json` dosyasındadır.

## Test sonuçları

7.500 müşteri, karar eşiği 0,5. Bütün seçimler doğrulama kümesinde yapıldı. Bu çalışmada test kümesi en sonda bir kez ölçüldü; projenin önceki sürümünde aynı test satırları kullanılmıştı.

| Model | Macro-F1 | Churn recall | Churn precision | Accuracy | Süre (sn) |
|---|---|---|---|---|---|
| Çoğunluk sınıfı | 0,416 | 0,000 | 0,000 | 0,711 | - |
| Lojistik regresyon | 0,695 | 0,737 | 0,512 | 0,721 | 0,1 |
| **Model A (seçilen)** | 0,878 ± 0,003 | 0,820 ± 0,006 | 0,833 ± 0,012 | 0,900 ± 0,003 | 15,5 |
| B1 | 0,662 ± 0,010 | 0,513 ± 0,029 | 0,523 ± 0,022 | 0,723 ± 0,011 | 53,9 |
| B2 (3e-4) | 0,666 ± 0,008 | 0,559 ± 0,026 | 0,512 ± 0,022 | 0,718 ± 0,013 | 56,3 |
| B2 (1e-3) | 0,684 ± 0,003 | 0,566 ± 0,029 | 0,544 ± 0,007 | 0,737 ± 0,003 | 62,4 |
| B3 (1e-4) | 0,792 ± 0,008 | 0,736 ± 0,019 | 0,683 ± 0,006 | 0,825 ± 0,006 | 73,2 |
| **B3 (1e-3) (seçilen)** | 0,876 ± 0,002 | 0,817 ± 0,004 | 0,830 ± 0,009 | 0,899 ± 0,002 | 71,3 |

Taban çizgileri tek kez hesaplandığı için standart sapmaları yok. Süre, bir tohumun CPU'daki toplam eğitim süresidir; B modellerinde ön eğitim ve B1 dahildir. A ile B3 (1e-3) arasındaki fark standart sapmalardan küçüktür.

## Sürümler

Sonuçlar Python 3.13.7, PyTorch 2.15.0 (CPU), scikit-learn 1.10.0, pandas 3.1.2 ve NumPy 2.5.3 ile üretildi. Colab'ın sürümleri farklıdır ve GPU kullanılırsa sayılar küçük miktarda değişebilir.
