import json

input_file = "veriseri_valid.jsonl"
output_file = "qa1.jsonl"

with open(input_file, "r", encoding="utf-8") as f_in, \
        open(output_file, "w", encoding="utf-8") as f_out:
    for line in f_in:
        line = line.strip()
        if not line:
            continue

        data = json.loads(line)
        question = None
        answer = None

        # 1) question-answer formatı
        if "question" in data and "answer" in data:
            question = data["question"]
            answer = data["answer"]

        # 2) prompt-completion formatı
        elif "prompt" in data and "completion" in data:
            question = data["prompt"]
            answer = data["completion"]

        # 3) messages formatı (role-based)
        elif "messages" in data:
            msgs = data["messages"]
            for msg in msgs:
                if msg["role"] == "user":
                    question = msg["content"]
                if msg["role"] == "assistant":
                    answer = msg["content"]

        # Eğer hem question hem answer bulunduysa yaz
        if question and answer:
            f_out.write(json.dumps({"question": question, "answer": answer}, ensure_ascii=False) + "\n")

print("Tamamlandı! Çıktı dosyası: qa.jsonl")
