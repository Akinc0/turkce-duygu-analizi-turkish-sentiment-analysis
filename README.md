# Türkçe Müşteri Yorumu Duygu Analizi / Turkish Customer Review Sentiment Analysis

[Türkçe](#türkçe) | [English](#english)

![Analiz paneli / Analysis dashboard](outputs/screens/02_tahmin_lime.png)

---

## Türkçe

Bu projede Türkçe e-ticaret yorumlarını **olumlu, olumsuz ve nötr** olarak sınıflandıran uçtan uca bir sistem geliştirdim. Klasik makine öğrenmesinden BERT'e kadar beş farklı modeli aynı veri üzerinde eğitip karşılaştırdım. Modellerin neden o kararı verdiğini görebilmek için açıklanabilir yapay zeka (XAI) yöntemlerini, yani LIME ve SHAP'ı kullandım. Hepsini bir araya getiren etkileşimli bir web paneli de hazırladım. Projeyi yüksek lisans dersimin final projesi olarak yaptım.

### Ne yaptım

- **Veri:** Hugging Face'teki `winvoker/turkish-sentiment-analysis-dataset` veri setini kullandım. Trendyol ve Hepsiburada yorumlarından oluşan 489.644 yorumdan, her sınıftan 8.000 örnek alarak dengeli 24.000 yorumluk bir veri seti oluşturdum. Verinin %80'iyle eğitim, %20'siyle test yaptım.
- **Türkçe ön işleme:** Türkçe'ye uygun küçük harfe çevirme (İ/I sorunu), gereksiz karakterlerin temizlenmesi, etkisiz kelimelerin atılması ve Zemberek ile kelime köklerinin bulunması.
- **Modeller:** TF-IDF ile Lojistik Regresyon, Random Forest ve XGBoost; PyTorch ile kendi yazdığım Bi-LSTM; ve ince ayar (fine-tuning) yaptığım BERTürk (`dbmdz/bert-base-turkish-cased`).
- **Açıklanabilirlik:** LIME ile tek bir yorum için hangi kelimenin kararı hangi yönde etkilediğini, SHAP ile de her sınıf için genel olarak en etkili kelimeleri gösterdim.
- **Arayüz:** Streamlit ile üç sekmeli bir panel: yorum analizi ve açıklaması, model karşılaştırması, SHAP grafikleri.

### Sonuçlar

Test setindeki (4.798 yorum) sonuçlar:

| Model | Doğruluk | F1 (makro) |
|---|---|---|
| **BERTürk** | **%94,6** | **%94,6** |
| Lojistik Regresyon | %86,3 | %86,2 |
| XGBoost | %85,3 | %85,1 |
| Random Forest | %84,5 | %84,3 |
| Bi-LSTM | %84,0 | %84,0 |

BERTürk açık ara en iyi sonucu verdi. Klasik modeller arasında en basiti olan Lojistik Regresyon'un daha karmaşık modellerden iyi çıkması da ilginç bir sonuç oldu. Tüm modellerde en çok zorlanılan ayrım olumlu ile olumsuz yorumlar arasındaydı. Örneğin "kargo yavaştı ama ürün harika" gibi karışık yorumlar bu duruma giriyor.

| Model karşılaştırması | SHAP: olumlu sınıf için en etkili kelimeler |
|---|---|
| ![Model karşılaştırma](outputs/screens/04_model_karsilastirma.png) | ![SHAP](outputs/figures/shap_global_Olumlu.png) |

### Klasör yapısı

```
src/
  config.py            yollar, etiketler ve ayarlar
  download_data.py     1) veri setini indirme
  preprocess.py        2) temizleme ve Zemberek ile kök bulma
  train_classical.py   3) Lojistik Regresyon, Random Forest, XGBoost
  bilstm_model.py      Bi-LSTM modeli
  train_bilstm.py      4) Bi-LSTM eğitimi
  train_bert.py        5) BERTürk ince ayarı
  xai.py               6) LIME ve SHAP
  predictors.py        tüm modeller için ortak tahmin arayüzü
  run_all.py           bütün adımları sırayla çalıştırır
app/dashboard.py       Streamlit paneli
outputs/               metrikler, karışıklık matrisleri, SHAP grafikleri, ekran görüntüleri
```

### Nasıl çalıştırılır

Python 3.12 ve Java 17 (Zemberek için) gerekiyor.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
python src/run_all.py            # veriyi indirir ve modelleri eğitir
streamlit run app/dashboard.py   # paneli açar
```

Eğitilmiş modeller toplamda yaklaşık 750 MB tuttuğu için repoya eklemedim. `run_all.py` hepsini yeniden üretiyor. BERTürk eğitimi ekran kartı olmadan uzun sürebilir. Windows için ayrıntılı anlatım [WINDOWS_KURULUM.md](WINDOWS_KURULUM.md) dosyasında.

---

## English

In this project I built an end-to-end system that classifies Turkish e-commerce reviews as **positive, negative or neutral**. I trained five different models, from classical machine learning to BERT, on the same data and compared them. To see why a model makes a given decision, I used explainable AI (XAI) methods, namely LIME and SHAP. I also built an interactive web dashboard that brings everything together. I did this project as the final project of a course in my master's program.

### What I did

- **Data:** I used the `winvoker/turkish-sentiment-analysis-dataset` from Hugging Face, which contains 489,644 reviews from Trendyol and Hepsiburada. I sampled 8,000 reviews per class to build a balanced set of 24,000 reviews, and split it 80% for training and 20% for testing.
- **Turkish preprocessing:** Turkish-aware lowercasing (the İ/I problem), cleaning unnecessary characters, removing stop words and finding word stems with Zemberek.
- **Models:** Logistic Regression, Random Forest and XGBoost on TF-IDF features; a Bi-LSTM I wrote in PyTorch; and a fine-tuned BERTurk (`dbmdz/bert-base-turkish-cased`).
- **Explainability:** LIME shows which words pushed a single prediction in which direction, and SHAP shows the most influential words for each class overall.
- **Interface:** A three-tab Streamlit dashboard: review analysis with explanations, model comparison, and SHAP charts.

### Results

On the test set (4,798 reviews):

| Model | Accuracy | F1 (macro) |
|---|---|---|
| **BERTurk** | **94.6%** | **94.6%** |
| Logistic Regression | 86.3% | 86.2% |
| XGBoost | 85.3% | 85.1% |
| Random Forest | 84.5% | 84.3% |
| Bi-LSTM | 84.0% | 84.0% |

BERTurk was clearly the best. Among the classical models, it was interesting that the simplest one, Logistic Regression, did better than the more complex ones. For all models, the hardest distinction was between positive and negative reviews, for example mixed reviews like "shipping was slow but the product is great".

### How to run

You need Python 3.12 and Java 17 (for Zemberek).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
python src/run_all.py            # downloads the data and trains the models
streamlit run app/dashboard.py   # opens the dashboard
```

The trained models add up to about 750 MB, so I did not include them in the repository. `run_all.py` reproduces all of them. Training BERTurk without a GPU can take a long time. The interface and code comments are in Turkish.
