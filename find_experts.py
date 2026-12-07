import json

with open("model.safetensors.index.json", "r", encoding="utf-8") as f:
    weight_map = json.load(f)["weight_map"]

expert_lines = [f"{k} -> {v}" for k, v in sorted(weight_map.items()) if "experts" in k]
shards = sorted({v for k, v in weight_map.items() if "experts" in k})

with open("experts_map.txt", "w", encoding="utf-8") as out:
    out.write("\n".join(expert_lines))

print(f"Найдено строк с experts: {len(expert_lines)}")
print("Они лежат в файлах:")
for s in shards:
    print(" ", s)
print("\nПолный список сохранён в experts_map.txt")