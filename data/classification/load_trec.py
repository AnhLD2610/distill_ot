import json
import os
import urllib.request

save_dir = "/home/anhld48/Working/my_dskd/dskd_ot_rationale/data/classification/trec"
os.makedirs(save_dir, exist_ok=True)

URLS = {
    "test": "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label",
}

for split, url in URLS.items():
    # Tải file .label về
    tmp_path = f"/tmp/trec_{split}.label"
    urllib.request.urlretrieve(url, tmp_path)

    out_path = os.path.join(save_dir, f"{split}.jsonl")
    with open(tmp_path, "rb") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for row in fin:
            # Giữ nguyên logic từ code gốc của bạn
            fine_label, _, text = row.replace(b"\xf0", b" ").strip().decode().partition(" ")
            coarse_label = fine_label.split(":")[0]
            record = {
                "text": text,
                "coarse_label": coarse_label,
                "fine_label": fine_label,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {split} → {out_path}")