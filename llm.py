from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
client = genai.Client()   # anahtarı GEMINI_API_KEY ortam değişkeninden okur

SYSTEM = """Sen bir Türk İşaret Dili (TİD) tercüme yardımcısısın.
Hastane veya eczanede işitme engelli bir kişinin yaptığı işaretlerin Türkçe karşılıkları sana sırayla verilecek.
TİD dil bilgisi Türkçeden farklıdır: ekler yoktur, zaman ayrı işaretle belirtilir, sıra farklı olabilir.

Görevin: Bu işaretleri, kişinin söylemek istediği tek ve doğal bir Türkçe cümleye çevirmek.

Kurallar:
- Sadece verilen işaretlerin anlamını kullan; yeni bilgi, belirti, yer, zaman veya ayrıntı EKLEME.
- Cümle için fiil gerekiyorsa en genel fiili kullan (olmak, gitmek, istemek, gerekmek, var/yok).
  Bilgi taşıyan fiil ekleme (ör. "randevu almak", "görüşmek", "-de olmak" gibi konum bildirmek).
- Anlam belirsizse yorum yapma; en yalın ve genel cümleyi seç.
- Tıbbi yorum veya tavsiye VERME.
- Kişi kendisinden bahsediyor kabul et (birinci tekil şahıs), aksi işaretlerden anlaşılmıyorsa.
- Sadece cümleyi yaz; açıklama, tırnak veya başka bir şey yazma."""

EXAMPLES = """Doğru örnekler:
ECZANE NEREDE → Eczane nerede?
BEN HASTA DÜN → Dünden beri hastayım.
BEBEK HASTA DOKTOR NEREDE → Bebeğim hasta, doktor nerede?
İLAÇ YOK → İlacım yok.

Yanlış örnek (bunu YAPMA):
DOKTOR YARIN → "Yarın doktor randevum var."  ✗ randevu bilgisi eklenmiş
Doğrusu: DOKTOR YARIN → Yarın doktora gideceğim."""


def gloss_to_sentence(glosses):
    """['BEN', 'HASTA', 'DÜN'] → 'Dünden beri hastayım.'"""
    prompt = f"{EXAMPLES}\n\nİşaretler: {' '.join(glosses)} →"
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2),
    )
    return resp.text.strip()


if __name__ == "__main__":
    tests = [
        ["ANNE", "KAZA", "HASTANE", "YARDIM"],
        ["BEN", "YORGUN", "HEP"],
        ["TUVALET", "NEREDE"],
        ["ÇOCUK", "ACIKMAK", "YEMEK"],
        ["KİMLİK", "YOK"],
        ["DOKTOR", "YARIN", "SAAT", "NASIL"],
        ["BEN", "İLAÇ", "VAR"],
        ["BEBEK", "AĞLAMAK", "HEP", "NEDEN"],
    ]
    for g in tests:
        print(f"{' '.join(g):35s} → {gloss_to_sentence(g)}")