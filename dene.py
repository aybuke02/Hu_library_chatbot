import json
import re

bad_lines = []

with open("kutuphane.jsonl", "r", encoding="utf-8", errors="replace") as f:
    lines = f.readlines()

fixed = []
for idx, line in enumerate(lines, 1):
    try:
        json.loads(line)
        fixed.append(line)
    except:
        print("❌ Bozuk satır:", idx, line)
        # Bazı durumlarda görünmez karakterleri temizleyelim
        clean = re.sub(r'[\x00-\x1F\x7F]', '', line)
        try:
            json.loads(clean)
            print("✔ Düzeldi:", idx)
            fixed.append(clean + "\n")
        except:
            print("⚠ Düzelmedi:", idx)

with open("qa_fixed.jsonl", "w", encoding="utf-8") as f:
    f.writelines(fixed)

print("Bitti → qa_fixed.jsonl oluşturuldu.")
