import os
import tempfile
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from predict import load_model, predict_video, THRESHOLD
from llm import gloss_to_sentence
from agent import decide

app = FastAPI(title="TİD Sağlık Çevirmeni API")
model, classes = load_model("transformer_aug_unk")


class Glosses(BaseModel):
    glosses: list[str]


class AgentState(BaseModel):
    sentences: list[str]
    qa: list[dict] = []
    rejected: list[str] = []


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
    return {"cumle": gloss_to_sentence(body.glosses)}


@app.post("/agent")
def agent_step(state: AgentState):
    return decide(state.sentences, state.qa, state.rejected)