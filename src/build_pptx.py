# -*- coding: utf-8 -*-
"""Projeyi baştan sona anlatan PowerPoint sunumunu üretir.
Açıklamalar birinci ağızdan ("ben yaptım") + gerçek kod parçaları + grafikler +
site ekran görüntüleri + test sonuçları.
Çıktı: sunum/Yorum_Analiz_Sunum.pptx
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "outputs" / "figures"
SCR = ROOT / "outputs" / "screens"
OUT = ROOT / "sunum"
OUT.mkdir(exist_ok=True)

# ---- Renkler ----
INDIGO = RGBColor(0x3B, 0x3F, 0x9E)
DARK = RGBColor(0x1F, 0x29, 0x37)
GRAY = RGBColor(0x55, 0x5F, 0x6D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODE_BG = RGBColor(0x1E, 0x1E, 0x2E)
CODE_FG = RGBColor(0xE6, 0xE6, 0xE6)
GREEN = RGBColor(0x1E, 0x8E, 0x3E)
LIGHT = RGBColor(0xF2, 0xF3, 0xF9)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _set(tf, text, size, color, bold=False, font="Calibri", align=PP_ALIGN.LEFT):
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run(); r.text = text
    f = r.font; f.size = Pt(size); f.bold = bold; f.color.rgb = color; f.name = font
    return p


def box(slide, x, y, w, h, fill=None, line=None):
    sp = slide.shapes.add_shape(1, x, y, w, h)  # rectangle
    sp.shadow.inherit = False
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(1)
    return sp


def textbox(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tb.text_frame.word_wrap = True
    return tb.text_frame


def header(slide, title, kicker=None):
    box(slide, 0, 0, SW, Inches(1.15), fill=INDIGO)
    tf = textbox(slide, Inches(0.5), Inches(0.18), Inches(12.3), Inches(0.9))
    if kicker:
        p = tf.paragraphs[0]; r = p.add_run(); r.text = kicker
        r.font.size = Pt(12); r.font.color.rgb = RGBColor(0xC7, 0xCB, 0xF0); r.font.bold = True
        p2 = tf.add_paragraph()
    else:
        p2 = tf.paragraphs[0]
    r2 = p2.add_run(); r2.text = title
    r2.font.size = Pt(28); r2.font.bold = True; r2.font.color.rgb = WHITE; r2.font.name = "Calibri"


def bullets(slide, items, x, y, w, h, size=15, gap=6):
    tf = textbox(slide, x, y, w, h)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        lvl = 0
        if isinstance(it, tuple):
            it, lvl = it
        bullet = "•  " if lvl == 0 else "–  "
        r = p.add_run(); r.text = bullet + it
        r.font.size = Pt(size if lvl == 0 else size - 2)
        r.font.color.rgb = DARK if lvl == 0 else GRAY
        p.level = lvl
    return tf


def code_block(slide, code, x, y, w, h, size=11, title=None):
    if title:
        cap = textbox(slide, x, y - Inches(0.32), w, Inches(0.3))
        _set(cap, title, 11, INDIGO, bold=True)
    bg = box(slide, x, y, w, h, fill=CODE_BG)
    tf = bg.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.15); tf.margin_right = Inches(0.1)
    tf.margin_top = Inches(0.1); tf.margin_bottom = Inches(0.1)
    lines = code.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.0
        r = p.add_run(); r.text = ln if ln else " "
        r.font.size = Pt(size); r.font.name = "Consolas"; r.font.color.rgb = CODE_FG
    return bg


def picture(slide, path, x, y, w=None, h=None, border=True):
    pic = slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    if border:
        pic.line.color.rgb = RGBColor(0xD0, 0xD3, 0xE0); pic.line.width = Pt(1)
    return pic


def caption(slide, text, x, y, w, size=11):
    tf = textbox(slide, x, y, w, Inches(0.3))
    _set(tf, text, size, GRAY, align=PP_ALIGN.CENTER)


def new(): return prs.slides.add_slide(BLANK)


# ======================================================================
# 1) KAPAK
# ======================================================================
s = new()
box(s, 0, 0, SW, SH, fill=INDIGO)
box(s, 0, Inches(5.0), SW, Inches(2.5), fill=RGBColor(0x2C, 0x2F, 0x7A))
tf = textbox(s, Inches(0.9), Inches(1.5), Inches(11.5), Inches(2.5))
_set(tf, "E-Ticaret Müşteri Yorum Analiz Paneli", 40, WHITE, bold=True)
p = tf.add_paragraph(); r = p.add_run()
r.text = "Türkçe Yorumlarda Duygu Analizi ve Açıklanabilir Yapay Zekâ (SHAP & LIME)"
r.font.size = Pt(20); r.font.color.rgb = RGBColor(0xC7, 0xCB, 0xF0)
tf2 = textbox(s, Inches(0.9), Inches(5.4), Inches(11.5), Inches(1.6))
for i, t in enumerate([
    "5 Model Karşılaştırması: Lojistik Regresyon · Random Forest · XGBoost · Bi-LSTM · BERTürk",
    "Veri: 24.000 dengeli e-ticaret yorumu  |  En iyi model: BERTürk %94.6 doğruluk",
    "Python · scikit-learn · PyTorch (MPS) · Transformers · Zemberek · SHAP · LIME · Streamlit",
]):
    p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
    r = p.add_run(); r.text = t; r.font.size = Pt(13); r.font.color.rgb = WHITE

# ======================================================================
# 2) PROJE AMACI
# ======================================================================
s = new(); header(s, "Proje Amacı ve Problem", "GİRİŞ")
bullets(s, [
    "E-ticaret yorumları işletmeler için kritik; ancak derin öğrenme modelleri çoğunlukla 'kara kutu' çalışır, kararının NEDENİNİ açıklayamaz.",
    "Amacım: Türkçe yorumları (Olumlu / Olumsuz / Nötr) yüksek doğrulukla sınıflandırmak.",
    "İkinci amacım: Modelin hangi kelimelere odaklandığını XAI (SHAP & LIME) ile ŞEFFAF hale getirmek.",
    "Geleneksel yöntemlerden modern Transformer mimarisine kadar 5 modeli karşılaştırdım.",
    "Sonucu, kullanıcının kendi metnini analiz edip açıklamasını görebileceği bir Streamlit paneli olarak sundum.",
], Inches(0.6), Inches(1.5), Inches(9.5), Inches(5), size=17, gap=12)
box(s, Inches(10.4), Inches(1.6), Inches(2.4), Inches(4.6), fill=LIGHT)
tf = textbox(s, Inches(10.55), Inches(1.8), Inches(2.1), Inches(4.3))
for i, (k, v) in enumerate([("Sınıf", "3 (Ol/Ol-/Nö)"), ("Veri", "24.000 yorum"),
                            ("Model", "5 adet"), ("XAI", "SHAP + LIME"),
                            ("En iyi", "BERTürk"), ("Doğruluk", "%94,6")]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(10)
    r = p.add_run(); r.text = k; r.font.size = Pt(12); r.font.color.rgb = GRAY
    p2 = tf.add_paragraph(); r2 = p2.add_run(); r2.text = v
    r2.font.size = Pt(16); r2.font.bold = True; r2.font.color.rgb = INDIGO

# ======================================================================
# 3) SİSTEM MİMARİSİ / PIPELINE
# ======================================================================
s = new(); header(s, "Sistem Mimarisi — Uçtan Uca Akış", "PIPELINE")
steps = [
    ("1. Veri İndirme", "Hugging Face'ten\n489.644 yorum\n→ dengeli 24.000"),
    ("2. Ön İşleme", "Temizlik + Stopword\n+ Zemberek\ngövdeleme"),
    ("3. Vektör/Tokenize", "TF-IDF (klasik)\nSözlük (LSTM)\nWordPiece (BERT)"),
    ("4. Model Eğitimi", "5 model\nMPS (Apple GPU)\nile hızlandırma"),
    ("5. XAI", "LIME (yerel)\nSHAP (global)\naçıklama"),
    ("6. Dashboard", "Streamlit web\npaneli\n(canlı analiz)"),
]
x = Inches(0.45); w = Inches(1.95); y = Inches(2.4); h = Inches(2.3)
for i, (t, d) in enumerate(steps):
    cx = x + i * Inches(2.12)
    box(s, cx, y, w, h, fill=LIGHT, line=INDIGO)
    tf = textbox(s, cx + Inches(0.1), y + Inches(0.15), w - Inches(0.2), h - Inches(0.3))
    _set(tf, t, 14, INDIGO, bold=True)
    p = tf.add_paragraph(); r = p.add_run(); r.text = d
    r.font.size = Pt(11); r.font.color.rgb = DARK
    if i < 5:
        ar = textbox(s, cx + w - Inches(0.02), y + Inches(0.9), Inches(0.25), Inches(0.5))
        _set(ar, "→", 22, INDIGO, bold=True)
caption(s, "Her adımı ayrı bir Python modülü olarak yazdım; src/run_all.py tümünü sırayla çalıştırır.",
        Inches(0.6), Inches(5.2), Inches(12), 14)

# ======================================================================
# 4) VERİ SETİ + İNDİRME KODU
# ======================================================================
s = new(); header(s, "Veri Seti ve İndirme", "ADIM 1")
bullets(s, [
    "Kaynak: Türkçe e-ticaret yorumları (Trendyol/Hepsiburada), 3 sınıf.",
    "Toplam 489.644 ham yorumu indirdim.",
    "Sınıf dengesizliğini gidermek için her sınıftan 8.000 örnek aldım → dengeli 24.000.",
    "Etiketleri Türkçeye çevirdim: Positive→Olumlu, Negative→Olumsuz, Notr→Nötr.",
], Inches(0.55), Inches(1.45), Inches(5.6), Inches(3), size=14, gap=10)
code_block(s, '''ds = load_dataset(
    "winvoker/turkish-sentiment-analysis-dataset")
df = pd.concat([ds[s].to_pandas() for s in ds])

# Etiketleri Türkçeye çevir
df["label"] = df["label_src"].map({
    "Negative":"Olumsuz","Notr":"Nötr","Positive":"Olumlu"})

# Dengeli alt-örnekleme (sınıf başına 8.000)
parts = [df[df.label==l].sample(8000, random_state=42)
         for l in LABELS]
balanced = pd.concat(parts).sample(frac=1)''',
    Inches(6.4), Inches(1.7), Inches(6.4), Inches(3.0), size=11.5, title="src/download_data.py")
box(s, Inches(0.55), Inches(4.7), Inches(5.6), Inches(2.2), fill=LIGHT)
tf = textbox(s, Inches(0.75), Inches(4.85), Inches(5.2), Inches(2.0))
_set(tf, "Dengeli dağılım (eğitim sonrası):", 13, INDIGO, bold=True)
for t in ["Olumlu    : 8.000", "Olumsuz : 8.000", "Nötr      : 8.000", "TOPLAM : 24.000"]:
    p = tf.add_paragraph(); r = p.add_run(); r.text = t
    r.font.name = "Consolas"; r.font.size = Pt(14); r.font.color.rgb = DARK; r.font.bold = "TOPLAM" in t

# ======================================================================
# 5) VERİ TEMİZLEME
# ======================================================================
s = new(); header(s, "Veri Temizleme — Türkçeye Özgü Adımlar", "ADIM 2 / A")
bullets(s, [
    "Türkçe küçük harf sorunu: 'İ'→'i', 'I'→'ı' (normal .lower() yanlış yapar).",
    "URL'leri ve www adreslerini sildim.",
    "Yalnızca Türkçe harfleri bıraktım; sayı, noktalama, emoji vb. temizledim.",
    "Çoklu boşlukları tek boşluğa indirdim.",
], Inches(0.55), Inches(1.45), Inches(5.7), Inches(3.2), size=14, gap=12)
code_block(s, '''# Türkçeye uygun küçük harf (İ/I problemi)
TR_MAP = str.maketrans({"I":"ı","İ":"i","Ş":"ş",
        "Ğ":"ğ","Ü":"ü","Ö":"ö","Ç":"ç"})
def tr_lower(s): return s.translate(TR_MAP).lower()

_clean_re = re.compile(r"[^a-zçğıöşü\\s]")
_url_re   = re.compile(r"http\\S+|www\\.\\S+")

def basic_clean(text):
    text = tr_lower(str(text))
    text = _url_re.sub(" ", text)     # URL sil
    text = _clean_re.sub(" ", text)   # sadece harf bırak
    return re.sub(r"\\s+", " ", text).strip()''',
    Inches(6.5), Inches(1.7), Inches(6.3), Inches(3.4), size=11.5, title="src/preprocess.py")
box(s, Inches(0.55), Inches(5.0), Inches(12.25), Inches(1.6), fill=LIGHT)
tf = textbox(s, Inches(0.75), Inches(5.15), Inches(11.8), Inches(1.4))
_set(tf, "Örnek:", 13, INDIGO, bold=True)
p = tf.add_paragraph(); r = p.add_run()
r.text = 'HAM : "Çaydanlık çok güzel ama 2 haftadır uğraşıyorum 😢 www.x.com"'
r.font.name = "Consolas"; r.font.size = Pt(12); r.font.color.rgb = DARK
p = tf.add_paragraph(); r = p.add_run()
r.text = 'TEMİZ: "çaydanlık çok güzel ama haftadır uğraşıyorum"'
r.font.name = "Consolas"; r.font.size = Pt(12); r.font.color.rgb = GREEN; r.font.bold = True

# ======================================================================
# 6) STOPWORD + ZEMBEREK LEMMATIZATION
# ======================================================================
s = new(); header(s, "Tokenizasyon · Stopword · Zemberek Gövdeleme", "ADIM 2 / B")
bullets(s, [
    "Metni kelimelere ayırdım (tokenizasyon).",
    "Anlam taşımayan etkisiz kelimeleri (stop-words) attım: 've, bir, çok, ama...'",
    "Zemberek ile her kelimeyi köküne indirdim (lemmatization): 'kuleyi'→'kule'.",
    "Hız için kelime bazlı ÖNBELLEK kullandım (78.000 benzersiz kelime bir kez analiz edildi).",
    "Not: Python 3.13'te kaldırılan typing.io için küçük bir uyumluluk shim'i yazdım.",
], Inches(0.55), Inches(1.45), Inches(5.9), Inches(4), size=13.5, gap=10)
code_block(s, '''from zemberek import TurkishMorphology
_morph = TurkishMorphology.create_with_defaults()
_cache = {}

def lemmatize_word(word):
    if word in _cache: return _cache[word]
    res = list(_morph.analyze(word))
    if res and not res[0].is_unknown():
        lemma = res[0].get_stem()   # kök: kuleyi -> kule
    else:
        lemma = word
    _cache[word] = tr_lower(lemma)
    return _cache[word]

def preprocess_text(text):
    toks = basic_clean(text).split()
    return " ".join(lemmatize_word(t) for t in toks
        if len(t) >= 2 and t not in STOPWORDS)''',
    Inches(6.7), Inches(1.55), Inches(6.1), Inches(4.1), size=11, title="src/preprocess.py")
caption(s, "Sonuç: 'uğraşıyorum→uğraş', 'istediğim→iste', 'kargolar→kargo' — çekim ekleri temizlenir, kelime havuzu küçülür.",
        Inches(0.55), Inches(5.7), Inches(12.2), 13)

# ======================================================================
# 7) TRAIN/TEST SPLIT + TF-IDF
# ======================================================================
s = new(); header(s, "Eğitim/Test Bölme ve TF-IDF Vektörleştirme", "ADIM 3 / A")
bullets(s, [
    "Veriyi %80 eğitim (19.192) / %20 test (4.799) olarak böldüm.",
    "Stratified bölme: her sınıfın oranı korunur.",
    "Klasik modeller için metni TF-IDF ile sayısallaştırdım.",
    "1-2 gram, 20.000 özellik, nadir kelimeler (min_df=2) elendi.",
], Inches(0.55), Inches(1.45), Inches(5.7), Inches(3), size=14, gap=11)
code_block(s, '''# Stratified bölme
train, test = train_test_split(
    df, test_size=0.2, random_state=42,
    stratify=df["label"])

# TF-IDF: 1-2 gram, 20.000 özellik
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2), max_features=20000,
    min_df=2, sublinear_tf=True)
X_train = vectorizer.fit_transform(train.clean_text)
X_test  = vectorizer.transform(test.clean_text)''',
    Inches(6.6), Inches(1.7), Inches(6.2), Inches(3.0), size=12, title="src/train_classical.py")

# ======================================================================
# 8) KLASİK MODELLER
# ======================================================================
s = new(); header(s, "Modeller 1-3: Lojistik Regresyon, Random Forest, XGBoost", "ADIM 3 / B")
bullets(s, [
    "Lojistik Regresyon — TF-IDF üzerinde temel (baseline) model.",
    "Random Forest — karar ağacı tabanlı topluluk öğrenmesi.",
    "XGBoost — gradyan artırma ile güçlü sınıflandırma.",
], Inches(0.55), Inches(1.4), Inches(5.7), Inches(2), size=14, gap=10)
code_block(s, '''models = {
 "LojistikRegresyon": LogisticRegression(
      max_iter=1000, C=5.0, class_weight="balanced"),
 "RandomForest": RandomForestClassifier(
      n_estimators=300, class_weight="balanced"),
 "XGBoost": XGBClassifier(
      n_estimators=400, max_depth=8,
      learning_rate=0.2, objective="multi:softprob",
      num_class=3, tree_method="hist"),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    joblib.dump(model, MODELS / f"{name}.joblib")''',
    Inches(6.6), Inches(1.55), Inches(6.2), Inches(3.6), size=11.5, title="src/train_classical.py")
caption(s, "Sonuç: Lojistik Regresyon %86,3 · XGBoost %85,3 · Random Forest %84,5",
        Inches(0.55), Inches(5.7), Inches(12.2), 14)

# ======================================================================
# 9) Bi-LSTM
# ======================================================================
s = new(); header(s, "Model 4: Bi-LSTM (Çift Yönlü LSTM)", "ADIM 4")
bullets(s, [
    "Metnin bağlamsal akışını İKİ yönde (ileri+geri) öğrenir.",
    "Embedding (128) → 2 katmanlı BiLSTM (256) → maskeli havuzlama → 3 sınıf.",
    "PyTorch ile yazdım, Apple M4 MPS (GPU) üzerinde eğittim.",
    "8 epoch; test doğruluğu ~%84.",
], Inches(0.55), Inches(1.45), Inches(5.6), Inches(3.2), size=14, gap=10)
code_block(s, '''class BiLSTMClassifier(nn.Module):
  def __init__(self, vocab, emb=128, hid=128):
    super().__init__()
    self.embedding = nn.Embedding(vocab, emb, padding_idx=0)
    self.lstm = nn.LSTM(emb, hid, num_layers=2,
        batch_first=True, bidirectional=True, dropout=0.4)
    self.fc = nn.Linear(hid*2, 3)
  def forward(self, x):
    out,_ = self.lstm(self.embedding(x))
    mask = (x!=0).unsqueeze(-1).float()      # pad'leri yok say
    pooled = (out*mask).sum(1)/mask.sum(1).clamp(min=1e-6)
    return self.fc(self.dropout(pooled))

device = torch.device("mps")   # Apple GPU''',
    Inches(6.4), Inches(1.6), Inches(6.4), Inches(3.7), size=10.5, title="src/bilstm_model.py")

# ======================================================================
# 10) BERTürk
# ======================================================================
s = new(); header(s, "Model 5: BERTürk (Transformer) — En İyi Model", "ADIM 5")
bullets(s, [
    "dbmdz/bert-base-turkish-cased — Türkçe için önceden eğitilmiş Transformer.",
    "BERT kendi alt-kelime tokenizer'ını kullandığı için HAM metinle fine-tune ettim.",
    "MPS (Apple GPU) üzerinde 2 epoch, AdamW, lr=2e-5.",
    "Test doğruluğu %94,6 — diğer tüm modelleri açık ara geçti.",
], Inches(0.55), Inches(1.45), Inches(5.7), Inches(3.4), size=14, gap=10)
code_block(s, '''tok = AutoTokenizer.from_pretrained(BERT_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BERT_MODEL, num_labels=3).to("mps")

opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
for epoch in range(2):
  for batch, y in train_loader:
    out = model(**batch, labels=y)
    out.loss.backward()
    clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
model.save_pretrained(MODELS / "berturk")''',
    Inches(6.5), Inches(1.6), Inches(6.3), Inches(3.4), size=11.5, title="src/train_bert.py")
caption(s, "Epoch 1: %94,1 → Epoch 2: %94,6 doğruluk",
        Inches(0.55), Inches(5.6), Inches(12.2), 15)

# ======================================================================
# 11) SONUÇLAR — TABLO
# ======================================================================
s = new(); header(s, "Test Sonuçları — 5 Modelin Karşılaştırması", "DEĞERLENDİRME")
rows = [("Model", "Doğruluk", "F1 (macro)", "Kesinlik", "Duyarlılık"),
        ("BERTürk", "94,6%", "0,946", "0,947", "0,946"),
        ("Lojistik Regresyon", "86,3%", "0,862", "0,862", "0,863"),
        ("XGBoost", "85,3%", "0,851", "0,852", "0,853"),
        ("Random Forest", "84,5%", "0,843", "0,844", "0,845"),
        ("Bi-LSTM", "84,0%", "0,840", "0,843", "0,840")]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.6), Inches(1.5),
                         Inches(7.2), Inches(3.6)).table
for ci, wdt in enumerate([2.4, 1.2, 1.2, 1.2, 1.2]):
    tbl.columns[ci].width = Inches(wdt)
for ri, row in enumerate(rows):
    for ci, val in enumerate(row):
        c = tbl.cell(ri, ci); c.text = val
        para = c.text_frame.paragraphs[0]; para.alignment = PP_ALIGN.CENTER if ci else PP_ALIGN.LEFT
        rn = para.runs[0]; rn.font.size = Pt(13)
        if ri == 0:
            rn.font.bold = True; rn.font.color.rgb = WHITE
            c.fill.solid(); c.fill.fore_color.rgb = INDIGO
        else:
            best = (ri == 1)
            rn.font.bold = best; rn.font.color.rgb = GREEN if best else DARK
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xE8, 0xF5, 0xE9) if best else WHITE
bullets(s, [
    "BERTürk, bağlamı anladığı için 'ama' içeren karışık yorumlarda çok daha başarılı.",
    "Klasik modeller (kelime-çantası) bu nüansları kaçırıyor.",
    "Tüm metrikler 4.799 örneklik bağımsız test kümesinde ölçüldü.",
], Inches(8.1), Inches(1.7), Inches(4.8), Inches(3.5), size=14, gap=14)

# ======================================================================
# 12) KARIŞIKLIK MATRİSLERİ
# ======================================================================
s = new(); header(s, "Karışıklık Matrisleri", "DEĞERLENDİRME")
picture(s, FIG / "cm_BERTurk.png", Inches(0.8), Inches(1.6), h=Inches(4.6))
picture(s, FIG / "cm_LojistikRegresyon.png", Inches(7.0), Inches(1.6), h=Inches(4.6))
caption(s, "BERTürk — köşegen çok güçlü", Inches(0.8), Inches(6.25), Inches(5.5), 13)
caption(s, "Lojistik Regresyon — daha fazla karışma", Inches(7.0), Inches(6.25), Inches(5.5), 13)

# ======================================================================
# 13) XAI — LIME
# ======================================================================
s = new(); header(s, "Açıklanabilir YZ — LIME (Yerel Açıklama)", "XAI / A")
bullets(s, [
    "LIME: tek bir yorum için modelin kararını kelime ağırlıklarıyla açıklar.",
    "Model-bağımsız: 5 modelin hepsinde aynı fonksiyonla çalışır.",
    "Yeşil = kararı destekleyen, Kırmızı = karşı çıkan kelimeler.",
], Inches(0.55), Inches(1.4), Inches(5.5), Inches(2.2), size=13.5, gap=9)
code_block(s, '''from lime.lime_text import LimeTextExplainer
explainer = LimeTextExplainer(class_names=LABELS)
exp = explainer.explain_instance(
    text, predictor.predict_proba,
    num_features=10, labels=[pred_idx])''',
    Inches(0.55), Inches(4.0), Inches(5.6), Inches(1.7), size=11.5, title="src/xai.py")
picture(s, SCR / "02_tahmin_lime.png", Inches(6.35), Inches(1.5), w=Inches(6.6))
caption(s, "'harika', 'bayıldım' → Olumlu;  'yavaştı' → karşı katkı", Inches(6.35), Inches(6.0), Inches(6.6), 13)

# ======================================================================
# 14) XAI — SHAP GLOBAL
# ======================================================================
s = new(); header(s, "Açıklanabilir YZ — SHAP (Global Etkiler)", "XAI / B")
bullets(s, [
    "SHAP: tüm veri setinde hangi kelimelerin GLOBAL olarak en etkili olduğunu gösterir.",
    "Oyun teorisi tabanlı Shapley değerleri ile hesaplanır.",
    "TF-IDF + Lojistik Regresyon üzerinde LinearExplainer kullandım.",
], Inches(0.55), Inches(1.35), Inches(12), Inches(1.3), size=13.5, gap=7)
picture(s, FIG / "shap_global_Olumlu.png", Inches(0.45), Inches(2.8), h=Inches(3.6))
picture(s, FIG / "shap_global_Olumsuz.png", Inches(4.45), Inches(2.8), h=Inches(3.6))
picture(s, FIG / "shap_global_Nötr.png", Inches(8.45), Inches(2.8), h=Inches(3.6))
caption(s, "Olumlu: güzel, tavsiye, gayet", Inches(0.5), Inches(6.7), Inches(4), 11)
caption(s, "Olumsuz: kötü, berbat", Inches(4.6), Inches(6.7), Inches(4), 11)
caption(s, "Nötr: ürün, fiyat, kalite", Inches(8.7), Inches(6.7), Inches(4), 11)

# ======================================================================
# 15) DASHBOARD — GENEL
# ======================================================================
s = new(); header(s, "Streamlit Dashboard — Ana Sayfa", "ARAYÜZ / 1")
picture(s, SCR / "01_landing.png", Inches(3.0), Inches(1.4), w=Inches(7.3))
bullets(s, [
    "Sol panel: model ve açıklama yöntemi seçimi + hazır örnekler.",
    "3 sekme: Analiz, Model Karşılaştırma, SHAP Global.",
    "Kullanıcı kendi metnini yazıp anında analiz edebilir.",
], Inches(0.4), Inches(2.0), Inches(2.5), Inches(4), size=11.5, gap=10)

# ======================================================================
# 16) DASHBOARD — ANALİZ
# ======================================================================
s = new(); header(s, "Dashboard — Canlı Analiz + LIME Açıklaması", "ARAYÜZ / 2")
picture(s, SCR / "02_tahmin_lime.png", Inches(2.9), Inches(1.35), h=Inches(5.25))
caption(s, "Kullanıcı metni → BERTürk tahmini (%99,6 Olumlu) → LIME kelime katkıları yan yana gösterilir.",
        Inches(0.6), Inches(6.75), Inches(12), 13)

# ======================================================================
# 17) DASHBOARD — KARŞILAŞTIRMA
# ======================================================================
s = new(); header(s, "Dashboard — Model Karşılaştırma Sekmesi", "ARAYÜZ / 3")
picture(s, SCR / "04_model_karsilastirma.png", Inches(2.9), Inches(1.35), h=Inches(5.25))
caption(s, "Metrik tablosu + performans grafiği + karışıklık matrisleri tek ekranda.",
        Inches(0.6), Inches(6.75), Inches(12), 13)

# ======================================================================
# 18) DASHBOARD — SHAP GLOBAL + ÇOKLU TAHMİN
# ======================================================================
s = new(); header(s, "Dashboard — SHAP Global ve Çoklu Model Tahmini", "ARAYÜZ / 4")
picture(s, SCR / "05_shap_global.png", Inches(0.5), Inches(1.5), w=Inches(6.3))
picture(s, SCR / "03_karsilastir_tablo.png", Inches(7.0), Inches(1.5), w=Inches(5.9))
caption(s, "SHAP Global sekmesi", Inches(0.5), Inches(6.7), Inches(6), 12)
caption(s, "'Tüm modellerle karşılaştır' — 5 modelin tahmini bir arada", Inches(7.0), Inches(6.7), Inches(6), 12)

# ======================================================================
# 19) TEKNİK ZORLUKLAR
# ======================================================================
s = new(); header(s, "Karşılaştığım Teknik Zorluklar ve Çözümleri", "DERINLIK")
bullets(s, [
    "Zemberek + Python 3.13 uyumsuzluğu: kaldırılan 'typing.io' modülü için bir uyumluluk shim'i yazdım.",
    ("Çözüm: sys.modules'a sahte typing.io enjekte ederek kütüphaneyi çalışır hale getirdim.", 1),
    "Lemmatization yavaşlığı: 24.000 yorum için kelime bazlı önbellek ile süreyi ~28 saniyeye indirdim.",
    "Apple Silicon segfault: PyTorch (MPS) + XGBoost aynı süreçte libomp çakışması yaşıyordu.",
    ("Çözüm: KMP_DUPLICATE_LIB_OK=TRUE + OMP_NUM_THREADS=1 ile çakışmayı giderdim.", 1),
    "RandomForest fork çökmesi: MPS başladıktan sonra tahmin için n_jobs=1 yaptım.",
    "BERT eğitim hızı: dizileri sabit 128 token'a doldurarak MPS üzerinde stabil eğitim sağladım.",
], Inches(0.6), Inches(1.5), Inches(12.2), Inches(5.5), size=14, gap=11)

# ======================================================================
# 20) SONUÇ
# ======================================================================
s = new(); header(s, "Sonuç ve Kazanımlar", "KAPANIŞ")
bullets(s, [
    "5 farklı modeli aynı veri ve metriklerle adil biçimde karşılaştırdım.",
    "En iyi sonucu %94,6 doğrulukla BERTürk verdi (Transformer'ın bağlam gücü).",
    "LIME ile yerel, SHAP ile global açıklamalar üreterek 'kara kutu' sorununu çözdüm.",
    "Tüm akışı, kullanıcının canlı deneyebileceği bir Streamlit paneline dönüştürdüm.",
    "Türkçe NLP (Zemberek), derin öğrenme (PyTorch/Transformers) ve XAI'yi uçtan uca birleştirdim.",
], Inches(0.6), Inches(1.5), Inches(8.4), Inches(4.5), size=16, gap=14)
box(s, Inches(9.4), Inches(1.6), Inches(3.4), Inches(4.6), fill=INDIGO)
tf = textbox(s, Inches(9.6), Inches(2.0), Inches(3.0), Inches(4))
_set(tf, "Proje Çıktıları", 16, WHITE, bold=True)
for t in ["✓ 5 eğitilmiş model", "✓ TF-IDF + sözlükler", "✓ LIME + SHAP modülü",
          "✓ Streamlit paneli", "✓ Tekrar üretilebilir", "   pipeline (run_all)"]:
    p = tf.add_paragraph(); p.space_after = Pt(8); r = p.add_run(); r.text = t
    r.font.size = Pt(13); r.font.color.rgb = WHITE

# kapanış teşekkür
s = new()
box(s, 0, 0, SW, SH, fill=INDIGO)
tf = textbox(s, Inches(1), Inches(3.0), Inches(11.3), Inches(1.5))
_set(tf, "Teşekkürler", 44, WHITE, bold=True, align=PP_ALIGN.CENTER)
tf2 = textbox(s, Inches(1), Inches(4.2), Inches(11.3), Inches(1))
_set(tf2, "Sorularınızı yanıtlamaktan memnuniyet duyarım.", 18,
     RGBColor(0xC7, 0xCB, 0xF0), align=PP_ALIGN.CENTER)

path = OUT / "Yorum_Analiz_Sunum.pptx"
prs.save(path)
print(f">> Kaydedildi: {path}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slayt)")
