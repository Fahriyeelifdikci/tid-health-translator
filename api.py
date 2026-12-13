import os
import tempfile
import traceback
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from predict import load_model, predict_video, THRESHOLD
from llm import gloss_to_sentence
from agent import decide, is_yes_no

app = FastAPI(title="TİD Sağlık Çevirmeni API")
model, classes = load_model("transformer_aug_unk")

MAX_QUESTIONS = 3


class Glosses(BaseModel):
    glosses: list[str]


class AgentState(BaseModel):
    sentences: list[str]
    qa: list[dict] = []
    rejected: list[str] = []


def error(msg, code=503):
    return JSONResponse(status_code=code, content={"mesaj": msg})


@app.get("/health")
def health():
    return {"status": "ok", "esik": THRESHOLD}


@app.post("/predict")
async def predict(video: UploadFile = File(...)):
    suffix = os.path.splitext(video.filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(await video.read())
        path = f.name
    try:
        top = predict_video(model, classes, path, k=3)
    except Exception:
        traceback.print_exc()
        return error("Video işlenemedi. Farklı bir video deneyin.", 500)
    finally:
        os.remove(path)

    if not top:
        return {"kabul": False, "isaret": None, "secenekler": [], "mesaj": "Videoda el/vücut bulunamadı."}
    best, conf = top[0]
    kabul = conf >= THRESHOLD and best != "BİLİNMEYEN"
    return {
        "kabul": kabul,
        "isaret": best if kabul else None,
        "guven": round(conf, 3),
        "bilinmeyen": best == "BİLİNMEYEN",
        "secenekler": [{"isaret": g, "guven": round(p, 3)} for g, p in top if g != "BİLİNMEYEN"],
    }


@app.post("/sentence")
def sentence(body: Glosses):
    for _ in range(2):
        try:
            return {"cumle": gloss_to_sentence(body.glosses)}
        except Exception:
            traceback.print_exc()
    return error("Cümle oluşturulamadı (dil modeline ulaşılamadı). Birkaç saniye sonra tekrar deneyin.")


@app.post("/agent")
def agent_step(state: AgentState):
    rejected = list(state.rejected)
    for _ in range(4):
        try:
            d = decide(state.sentences, state.qa, rejected)
        except Exception:
            traceback.print_exc()          # hatanın sebebini terminale yaz
            continue
        if d.get("action") == "ask":
            q = d.get("question", "")
            if len(state.qa) >= MAX_QUESTIONS:
                continue
            if not is_yes_no(q):
                rejected.append(q)
                continue
        d["reddedilen_sorular"] = rejected
        return d

    # Yedek not: agent geçerli bir çıktı üretemezse
    return {
        "action": "note",
        "note": {
            "hasta": "belirtilmedi",
            "talep_veya_durum": " / ".join(state.sentences),
            "sure": "belirtilmedi",
            "ek_bilgiler": [f"{x.get('soru')} → {x.get('cevap')}" for x in state.qa],
            "belirsizlikler": ["Asistan geçerli bir not üretemedi; kaynak cümlelere bakınız."],
            "kaynak_cumleler": state.sentences,
        },
        "reddedilen_sorular": rejected,
    }