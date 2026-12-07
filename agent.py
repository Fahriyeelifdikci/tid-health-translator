import json
from google.genai import types
from llm import client, MODEL, gloss_to_sentence

AGENT_SYSTEM = """Sen bir hastane kabul asistanısın (agent).
İşitme engelli bir hasta, sınırlı sayıda işaretle derdini anlatıyor. Hastanın onayladığı cümleler sana verilecek.
Amacın: doktor için kısa ve doğru bir hasta notu hazırlamak.

Her adımda SADECE şu iki eylemden birini seç ve JSON döndür:

1) Bilgi eksikse, hastaya EVET veya HAYIR ile cevaplayabileceği TEK bir soru sor:
   {"action": "ask", "question": "..."}
   - Soru KAPALI uçlu olmalı ve "mı/mi/mu/mü" ile bitmeli.
   - Her soru TEK bir şeyi sormalı ("ve", "veya" kullanma).
   - "ne zaman, ne kadar, ne, hangi, nasıl, neden, kim" gibi açık uçlu kelimeler KULLANMA.
   Doğru: "Bebeğinizin şikayeti dünden beri mi?"  "Bebeğinizin ateşi var mı?"
   Yanlış: "Bebeğiniz ne zamandan beri ağlıyor?"  "Ateşi veya başka belirtisi var mı?"
   Önemli eksikler: Hasta kim? Derdi ne? Ne zamandan beri (dün / bugün gibi seçeneklerle sor)?

2) Bilgi yeterliyse ya da 3 soru sorduysan notu yaz:
   {"action": "note", "note": {
       "hasta": "...",
       "talep_veya_durum": "...",
       "sure": "... (bilinmiyorsa 'belirtilmedi')",
       "ek_bilgiler": ["..."],
       "belirsizlikler": ["emin olmadığın her şeyi buraya yaz"],
       "kaynak_cumleler": ["hastanın onayladığı cümleler"]
   }}

Kurallar:
- Hastanın söylemediği hiçbir bilgiyi nota yazma. Soruların cevaplarını kullanabilirsin.
- Teşhis koyma, tıbbi tavsiye verme.
- En fazla 3 soru sor."""

OPEN_WORDS = ["ne zaman", "ne kadar", "hangi", "nasıl", "neden", "kim ", " ne ", " veya ", " ve "]

PARTICLES = {"mı", "mi", "mu", "mü", "mısınız", "misiniz", "musunuz", "müsünüz",
             "mıydı", "miydi", "muydu", "müydü"}

def is_yes_no(q):
    words = q.lower().replace("?", " ").replace(",", " ").split()
    has_particle = any(w in PARTICLES for w in words)
    q2 = " " + " ".join(words) + " "
    return has_particle and not any(w in q2 for w in OPEN_WORDS)


def decide(sentences, qa, rejected):
    state = {"onaylanan_cumleler": sentences,
             "sorular_ve_cevaplar": qa,
             "sorulan_soru_sayisi": len(qa),
             "reddedilen_sorular_bunlari_tekrar_sorma": rejected}
    resp = client.models.generate_content(
        model=MODEL,
        contents=json.dumps(state, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=AGENT_SYSTEM,
            temperature=0.2,
            response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def main():
    sentences, qa = [], []
    print("İşaretleri boşlukla ayırarak yaz (ör: BEN HASTA DÜN). Bitirmek için boş Enter.\n")

    # 1) Hasta anlatır (şimdilik işaretleri biz yazıyoruz; sonra görüntü modeli verecek)
    while True:
        g = input("İşaretler: ").strip().upper().split()
        if not g:
            break
        s = gloss_to_sentence(g)
        ok = input(f"  → \"{s}\"  Doğru mu? (e/h): ").strip().lower()
        if ok == "e":
            sentences.append(s)
        else:
            print("  Tamam, tekrar işaret yapın.")

    if not sentences:
        print("Onaylanan cümle yok.")
        return

    # 2) Agent döngüsü
    rejected = []
    while True:
        d = decide(sentences, qa, rejected)
        if d.get("action") == "ask" and len(qa) < 3:
            q = d["question"]
            if not is_yes_no(q) and len(rejected) < 3:     # guardrail
                print(f"  (⚠️ reddedildi, evet/hayır sorusu değil: {q})")
                rejected.append(q)
                continue
            ans = input(f"\n🤖 Soru: {q} (EVET/HAYIR): ").strip().upper()
            qa.append({"soru": q, "cevap": ans})
        else:
            print("\n📋 HASTA NOTU")
            print(json.dumps(d.get("note", d), ensure_ascii=False, indent=2))
            break
if __name__ == "__main__":
    main()