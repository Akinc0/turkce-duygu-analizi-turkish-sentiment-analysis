"""Çalışan Streamlit dashboard'unun her sayfasının ekran görüntüsünü alır.
Önce dashboard çalışıyor olmalı:  ./run_app.sh  (port 8520)
"""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "screens"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8520"
EXAMPLE = "Kargo çok yavaştı ama ürün gerçekten harika, kalitesine bayıldım."


def shot(page, name):
    page.screenshot(path=str(OUT / name), full_page=True)
    print("   kaydedildi:", name)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        print(">> Sayfa açılıyor...")
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.wait_for_selector("text=E-Ticaret Müşteri Yorum", timeout=60000)
        page.wait_for_timeout(2500)
        shot(page, "01_landing.png")

        # ---- Analiz + LIME ----
        print(">> Metin giriliyor ve Analiz Et tıklanıyor (BERTürk + LIME)...")
        page.locator("textarea").first.fill(EXAMPLE)
        page.get_by_role("button", name="Analiz Et").click()
        # LIME grafiği / Tahmin başlığı gelene kadar bekle (BERT LIME yavaş)
        page.wait_for_selector("text=LIME —", timeout=240000)
        page.wait_for_timeout(2000)
        shot(page, "02_tahmin_lime.png")

        # ---- Tüm modellerle karşılaştır ----
        print(">> Tüm Modellerle Karşılaştır...")
        page.get_by_role("button", name="Tüm Modellerle Karşılaştır").click()
        page.wait_for_selector("text=Tüm modellerin tahmini", timeout=180000)
        page.wait_for_timeout(2500)
        shot(page, "03_karsilastir_tablo.png")

        # ---- Tab 2: Model Karşılaştırma ----
        print(">> Model Karşılaştırma sekmesi...")
        page.get_by_role("tab", name="Model Karşılaştırma").click()
        page.wait_for_selector("text=Performans Karşılaştırması", timeout=60000)
        page.wait_for_timeout(2500)
        shot(page, "04_model_karsilastirma.png")

        # ---- Tab 3: SHAP Global ----
        print(">> SHAP Global sekmesi...")
        page.get_by_role("tab", name="SHAP Global").click()
        page.wait_for_selector("text=Global Kelime Etkileri", timeout=60000)
        page.wait_for_timeout(2500)
        shot(page, "05_shap_global.png")

        browser.close()
    print(">> Tüm ekran görüntüleri:", OUT)


if __name__ == "__main__":
    main()
