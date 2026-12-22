# Windows'ta Kurulum ve Çalıştırma

Bu rehber projeyi Windows bir bilgisayarda sıfırdan kurup çalıştırmak için adım adım yazıldı.

## 1. Ön gereksinimler

**Python 3.12** (önerilen)
- https://www.python.org/downloads/ adresinden Python 3.12.x sürümünü indirin.
- Kurulumda "Add Python to PATH" kutusunu işaretleyin.
- Python 3.11 ve 3.13 de çalışır, ama en uyumlusu 3.12.

**Java JDK 17** (Zemberek için gerekli)
- Proje, Türkçe kelimelerin kökünü bulmak için Zemberek kütüphanesini kullanıyor. Zemberek de Java istiyor.
- https://adoptium.net/temurin/releases/?version=17 adresinden Temurin JDK 17'yi (.msi) indirip kurun.
- Kurulumda "Set JAVA_HOME" ve "Add to PATH" seçeneklerini işaretleyin.
- Kontrol etmek için yeni bir terminalde `java -version` yazın. "17.x.x" görmelisiniz.

## 2. Kurulum (tek seferlik)

Proje klasöründe Komut İstemi'ni (cmd) açıp sırayla şunları çalıştırın:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

`pip install` adımı ilk seferde 5-10 dakika sürebilir, çünkü torch ve transformers büyük paketler.

PowerShell'de "script çalıştırma engellendi" hatası alırsanız PowerShell yerine Komut İstemi'ni (cmd) kullanın.

## 3. Modelleri eğitme

Eğitilmiş modeller boyutları nedeniyle (toplam yaklaşık 750 MB) repoda yer almıyor. Veri setini indirip modelleri eğitmek için:

```bat
.venv\Scripts\activate
python src\run_all.py
```

Bu komut veriyi indirir, ön işler, beş modeli eğitir ve SHAP grafiklerini üretir. BERTürk eğitimi ekran kartı olmadan saatler sürebilir. Sadece hızlı bir deneme yapmak isterseniz ilk üç adımı tek tek çalıştırmanız yeterli, panel yalnızca eğitilmiş modelleri gösterir:

```bat
cd src
python download_data.py
python preprocess.py
python train_classical.py
```

## 4. Paneli başlatma

Proje klasöründeki `run_app.bat` dosyasına çift tıklayın ya da terminalden:

```bat
.venv\Scripts\activate
streamlit run app\dashboard.py
```

Tarayıcıda http://localhost:8501 adresi açılır.

## 5. Paneli kullanma

1. Sol taraftan bir model seçin (örneğin BERTürk).
2. Bir yorum yazın ya da hazır örneklerden birine tıklayın: "Kargo çok yavaştı ama ürün harika"
3. "Analiz Et" butonuna basın. Tahmin ve LIME açıklaması (hangi kelimenin kararı ne yönde etkilediği) görünür.
4. "Model Karşılaştırma" sekmesinde beş modelin başarı tablosu ve grafikleri var.
5. "SHAP Global" sekmesinde genel olarak en etkili kelimeler var.

## 6. Sorun giderme

| Sorun | Çözüm |
|---|---|
| `java is not recognized` ya da Zemberek hatası | Java JDK 17 kurulu değil. 1. adımı yapıp terminali yeniden açın. |
| `python is not recognized` | Python PATH'e eklenmemiş. Python'u "Add to PATH" işaretli olarak yeniden kurun. |
| PowerShell'de `activate` engellendi | cmd kullanın ya da `Set-ExecutionPolicy -Scope Process Bypass` komutunu çalıştırın. |
| `pip install` yavaş ya da yarıda kesildi | Komutu tekrar çalıştırın, pip kaldığı yerden devam eder. |
| 8501 portu dolu | `streamlit run app\dashboard.py --server.port 8502` |
| Panelde bazı modeller görünmüyor | O modeller henüz eğitilmemiş. 3. adıma bakın. |
| Tahmin yavaş | Ekran kartı olmadan normal. BERTürk tek yorumda 2-5 saniye sürebilir. Daha hızlı sonuç için Lojistik Regresyon'u seçin. |
