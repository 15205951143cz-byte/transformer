import os
from datasets import load_from_disk

data_path = "/opt/data/private/lionel/transformer/data/iwslt2017-en-de"
output_dir = "/opt/data/private/lionel/transformer/data/bpe"
os.makedirs(output_dir, exist_ok=True)

dataset = load_from_disk(data_path)

# 提取训练集
train_en_path = os.path.join(output_dir, "train.en")
train_de_path = os.path.join(output_dir, "train.de")

with open(train_en_path, "w", encoding="utf-8") as f_en, open(train_de_path, "w", encoding="utf-8") as f_de:
    for ex in dataset["train"]:
        en = ex["translation"]["en"].strip()
        de = ex["translation"]["de"].strip()
        if en and de:
            f_en.write(en + "\n")
            f_de.write(de + "\n")

print("✅ Train files created:", train_en_path, train_de_path)
