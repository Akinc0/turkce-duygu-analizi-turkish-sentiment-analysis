"""2. ADIM — Ön işleme.

- Türkçe'ye uygun küçük harfe çevirme (İ/I sorunu)
- URL, sayı, noktalama temizliği
- Tokenizasyon
- Türkçe stop-word atma
- Zemberek ile gövdeleme (lemmatization) — kelime bazlı önbellekli
- Stratified train/test split
"""
import re
import zemberek_compat  # noqa: F401  (Python 3.13 typing.io shim)
import pandas as pd
from sklearn.model_selection import train_test_split
from zemberek import TurkishMorphology

from config import DATA_RAW, DATA_PROC, RANDOM_STATE

STOPWORDS = set("""
acaba altı altmış ama ancak arada artık asla aslında aslen az bana bazen bazı bazıları belki ben
beni benim beri beş bile bir biraz birçoğu birçok biri birisi birkaç birşey biz bize bizi bizim böyle
böylece bu buna bunda bundan bunlar bunları bunların bunu bunun burada bütün çoğu çoğunu çok çünkü da
daha dahi de defa değil diğer diye doksan dokuz dolayı dolayısıyla dört edecek eden ederek edilecek
ediliyor edilmesi ediyor elbette elli en etmesi etti ettiği ettiğini eğer fakat falan filan gibi göre
hala hangi hani hatta hem henüz hep hepsi her herhangi herkes herkese herkesi hiç hiçbir iki ile ilgili
ise işte itibaren itibariyle kadar karşın kendi kendilerine kendini kendisi kendisine kendisini kez ki
kim kime kimi kimse kırk milyar milyon mu mü mı nasıl ne neden nedenle nerde nerede nereye niye niçin o
olan olarak oldu olduğu olduğunu olduğunu olmadı olmadığı olmak olması olmayan olmaz olsa olsun olup
olur olursa oluyor on ona ondan onlar onlara onları onların onu onun otuz oysa öbür öyle öylece pek
peki rağmen sana sanki sekiz seksen sen senden seni senin siz sizden size sizi sizin sonra şayet şey
şeyden şeyi şeyler şöyle şu şuna şunda şundan şunları şunu tarafından trilyon tüm üç var vardı ve veya
ya yani yapacak yapılan yapılması yapıyor yapmak yaptı yaptığı yaptığını yaptıkları yedi yerine yetmiş
yine yirmi yoksa yüz zaten çünkü mı mi mu mü da de
""".split())

TR_MAP = str.maketrans({"I": "ı", "İ": "i", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç"})


def tr_lower(s: str) -> str:
    return s.translate(TR_MAP).lower()


# yalnızca Türkçe harfler ve boşluk kalsın
_clean_re = re.compile(r"[^a-zçğıöşü\s]")
_url_re = re.compile(r"http\S+|www\.\S+")


def basic_clean(text: str) -> str:
    text = tr_lower(str(text))
    text = _url_re.sub(" ", text)
    text = _clean_re.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print(">> Zemberek yükleniyor...")
_morph = TurkishMorphology.create_with_defaults()
_lemma_cache: dict[str, str] = {}


def lemmatize_word(word: str) -> str:
    if word in _lemma_cache:
        return _lemma_cache[word]
    try:
        results = list(_morph.analyze(word))
        if results and not results[0].is_unknown():
            lemma = results[0].get_stem()  # kelimenin kökü (ör. kuleyi -> kule)
            if not lemma or lemma in ("UNK", "Unk"):
                lemma = word
        else:
            lemma = word
    except Exception:
        lemma = word
    lemma = tr_lower(lemma)
    _lemma_cache[word] = lemma
    return lemma


def preprocess_text(text: str) -> str:
    cleaned = basic_clean(text)
    tokens = cleaned.split()
    out = []
    for t in tokens:
        if len(t) < 2 or t in STOPWORDS:
            continue
        lemma = lemmatize_word(t)
        if len(lemma) >= 2 and lemma not in STOPWORDS:
            out.append(lemma)
    return " ".join(out)


def main():
    df = pd.read_csv(DATA_RAW / "reviews_raw.csv")
    print(f">> {len(df):,} yorum okundu. Ön işleme başlıyor...")

    cleaned = []
    n = len(df)
    for i, txt in enumerate(df["text"].tolist()):
        cleaned.append(preprocess_text(txt))
        if (i + 1) % 2000 == 0:
            print(f"   {i+1:,}/{n:,} işlendi  (benzersiz kelime önbelleği: {len(_lemma_cache):,})")
    df["clean_text"] = cleaned

    # boş kalanları at
    before = len(df)
    df = df[df["clean_text"].str.len() > 1].reset_index(drop=True)
    print(f">> {before - len(df)} boş örnek atıldı. Kalan: {len(df):,}")

    # Stratified split
    train, test = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    train.to_csv(DATA_PROC / "train.csv", index=False)
    test.to_csv(DATA_PROC / "test.csv", index=False)
    print(f">> Kaydedildi: train={len(train):,}  test={len(test):,}")
    print("\n   Train etiket dağılımı:")
    print(train["label"].value_counts())
    print("\n   Örnek (ham -> temiz):")
    for _, row in train.head(3).iterrows():
        print("   HAM :", row["text"][:80])
        print("   TEMZ:", row["clean_text"][:80])
        print("   ---")


if __name__ == "__main__":
    main()
