from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer, util
import json
import subprocess

# ============================================
#  LOG RENKLERI
# ============================================
class Color:
    GREEN = "\033[92m"
    BLUE = "\033[94m"
    YELLOW = "\033[93m"
    END = "\033[0m"


def log_context(user_msg, ctx_items):
    print(Color.BLUE + "\n===== EMBEDDING KONTEXT =====")
    print(f"Soru: {user_msg}")
    for i, item in enumerate(ctx_items, 1):
        print(f"\n[{i}] skor={item['score']:.3f}")
        print(f"Soru : {item['question']}")
        print(f"Cevap: {item['answer'][:150]}...")
    print("===== SON =====\n" + Color.END)


def log_answer(answer):
    print(Color.YELLOW + "\n===== LLaMA CEVAP =====")
    print(answer)
    print("===== SON =====\n" + Color.END)


# ============================================
#  EMBEDDING MODEL + JSONL YÜKLE
# ============================================
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

QA = []
with open("son.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            QA.append(json.loads(line))

questions = [item["question"] for item in QA]
q_embeddings = embed_model.encode(questions, convert_to_tensor=True)

TOP_K = 5               # LLaMA'ya verilecek maksimum QA sayısı
MIN_CONTEXT_SCORE = 0.40  # Bu skorun altındaki sonuçları bağlama koyma


# ============================================
#  BENZER QA BUL (RAG)
# ============================================
def retrieve_context(user_msg, top_k=TOP_K):
    """
    Kullanıcı sorusuna en yakın TOP_K soru-cevap çiftini döner.
    """
    if not QA:
        return []

    user_emb = embed_model.encode(user_msg, convert_to_tensor=True)
    scores = util.cos_sim(user_emb, q_embeddings)[0]

    k = min(top_k, len(QA))
    top_scores, top_indices = scores.topk(k=k)

    ctx_items = []
    for score, idx in zip(top_scores, top_indices):
        s = float(score.item())
        if s < MIN_CONTEXT_SCORE:
            continue  # çok alakasızsa bağlama koyma
        qa = QA[int(idx)]
        ctx_items.append({
            "question": qa["question"],
            "answer": qa["answer"],
            "score": s
        })

    return ctx_items


# ============================================
#  LLaMA ÇAĞIR
# ============================================
def ask_llama(prompt: str) -> str:
    """
    Ollama ile local LLaMA modelini çağırır.
    """
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="ignore"
    )
    return result.stdout.strip()


# ============================================
#  PROMPT OLUŞTUR
# ============================================
def build_prompt(user_msg, ctx_items):
    if ctx_items:
        ctx_blocks = []
        for i, item in enumerate(ctx_items, 1):
            ctx_blocks.append(
                f"Soru {i}: {item['question']}\nCevap {i}: {item['answer']}"
            )
        context_text = "\n\n".join(ctx_blocks)
    else:
        context_text = "Uygun önbilgi bulunamadı."

    prompt = f"""
Sen Hacettepe Üniversitesi Kütüphanesi için Türkçe bir yardım asistanısın.

Aşağıda kütüphane ile ilgili daha önce hazırlanmış soru–cevaplar (resmî bilgiler) var:

{context_text}

Kurallar:
- Cevaplarını yalnızca bu soru–cevaplarda verilen bilgilere dayanarak ver.
- Eğer bu bilgiler kullanıcının sorusunu cevaplamak için yeterli DEĞİLSE
  sadece ve aynen şu cümleyi yaz:
  "Bu soruyla ilgili bilgim yok."
- Yeni bilgi uydurma, linkleri değiştirme veya tahmin yazma.
- Kısa, net ve Türkçe cevap ver. Gerekirse maddeler kullanabilirsin.

Kullanıcının sorusu:
{user_msg}

Asistanın cevabı:
"""
    return prompt


# ============================================
#  CHATBOT ANA FONKSİYONU
# ============================================
def chatbot(user_msg):
    # 1) Bağlamı çek (embedding ile en benzer QA'lar)
    ctx_items = retrieve_context(user_msg)
    log_context(user_msg, ctx_items)

    # 2) LLaMA promptunu hazırla
    prompt = build_prompt(user_msg, ctx_items)

    # 3) LLaMA'dan cevap al
    answer = ask_llama(prompt)
    log_answer(answer)

    return {
        "type": "llm",
        "context_size": len(ctx_items),
        "answer": answer
    }


# ============================================
#  FLASK
# ============================================
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("chat.html")  # mevcut mini arayüzünü kullanıyoruz

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "invalid request"}), 400

    msg = data["message"].strip()
    response = chatbot(msg)
    return jsonify(response)


if __name__ == "__main__":
    app.run(port=5000, debug=True)
