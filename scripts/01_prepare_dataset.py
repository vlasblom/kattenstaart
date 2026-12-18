import os
import shutil
import random
import yaml

# Instellingen & mappen
POSE_DIR = "Onderzoek_Kattenstaart_Pose.v1i.yolov8"
CLS_DIR = "Onderzoek_Kat_Classification.v1i.folder"
OUT_CLS = "dataset_cls"
OUT_POSE = "dataset_pose"
OUT_BLIND = "testset_blind_voor_studiegenoot"
SEED = 42  # Zorgt ervoor dat de willekeurige splitsing altijd reproduceerbaar is

def get_base_name(filename):
    """Haalt de originele bestandsnaam terug vóór de Roboflow hash ('.rf.')."""
    if "_jpg.rf." in filename:
        return filename.split("_jpg.rf.")[0] + ".jpg"
    if "_png.rf." in filename:
        return filename.split("_png.rf.")[0] + ".png"
    return filename

# 1. Lees data.yaml van het Pose-project om te zien welke class-ID bij 'reject' hoort
with open(os.path.join(POSE_DIR, "data.yaml"), "r") as f:
    pose_yaml = yaml.safe_load(f)
pose_names = pose_yaml["names"]
reject_id = pose_names.index("reject") if "reject" in pose_names else -1

# 2. Verzamel geldige Pose-foto's (geen 'reject' en wel een geldig labelbestand)
pose_valid = {}
pose_img_dir = os.path.join(POSE_DIR, "train", "images")
pose_lbl_dir = os.path.join(POSE_DIR, "train", "labels")

for img_file in os.listdir(pose_img_dir):
    if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    lbl_file = os.path.splitext(img_file)[0] + ".txt"
    lbl_path = os.path.join(pose_lbl_dir, lbl_file)
    
    if not os.path.exists(lbl_path):
        continue
        
    with open(lbl_path, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
        
    # Sla over als er geen label is of als het label 'reject' is
    if not lines:
        continue
    class_id = int(lines[0].split()[0])
    if class_id == reject_id:
        continue
        
    base_name = get_base_name(img_file)
    pose_valid[base_name] = {
        "img_path": os.path.join(pose_img_dir, img_file),
        "lbl_path": lbl_path,
        "orig_lines": lines
    }

# 3. Verzamel geldige Classification-foto's en koppel ze
cls_train_dir = os.path.join(CLS_DIR, "train")
paired_up = []
paired_not_up = []

for class_folder in os.listdir(cls_train_dir):
    folder_path = os.path.join(cls_train_dir, class_folder)
    if not os.path.isdir(folder_path) or class_folder == "reject":
        continue
        
    for img_file in os.listdir(folder_path):
        if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base_name = get_base_name(img_file)
        
        # Alleen behouden als de foto OOK in het Pose-project is goedgekeurd
        if base_name in pose_valid:
            item = {
                "base_name": base_name,
                "orig_cls": class_folder,
                "binary_cls": "tail_up" if class_folder == "tail_up" else "not_tail_up",
                "cls_img_path": os.path.join(folder_path, img_file),
                "pose_img_path": pose_valid[base_name]["img_path"],
                "pose_lbl_path": pose_valid[base_name]["lbl_path"],
                "pose_lines": pose_valid[base_name]["orig_lines"]
            }
            if item["binary_cls"] == "tail_up":
                paired_up.append(item)
            else:
                paired_not_up.append(item)

print(f"Dubbel goedgekeurd - tail_up: {len(paired_up)}, not_tail_up: {len(paired_not_up)}")

# 4. Balanceer op 200 per klasse (totaal 400) en maak de 260 / 40 / 100 splitsing
random.seed(SEED)
random.shuffle(paired_up)
random.shuffle(paired_not_up)

n_per_class = min(200, len(paired_up), len(paired_not_up))
if n_per_class < 200:
    print(f"Let op: minder dan 200 per klasse beschikbaar, we gebruiken {n_per_class} per klasse.")

up_sel = paired_up[:n_per_class]
not_up_sel = paired_not_up[:n_per_class]

# Splits verhoudingsgewijs (130 train / 20 dev / 50 test bij 200 per klasse)
n_test = int(n_per_class * 0.25)   # 50 per klasse -> 100 totaal
n_dev = int(n_per_class * 0.10)    # 20 per klasse -> 40 totaal

splits = {
    "test":  up_sel[:n_test] + not_up_sel[:n_test],
    "val":   up_sel[n_test:n_test+n_dev] + not_up_sel[n_test:n_test+n_dev],
    "train": up_sel[n_test+n_dev:] + not_up_sel[n_test+n_dev:]
}

# 5. Kopieer bestanden naar de nieuwe, schone mappenstructuren
for out_dir in [OUT_CLS, OUT_POSE, OUT_BLIND]:
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
os.makedirs(OUT_BLIND, exist_ok=True)

for split_name, items in splits.items():
    for item in items:
        # A. Classification mapstructuur
        cls_dest_dir = os.path.join(OUT_CLS, split_name, item["binary_cls"])
        os.makedirs(cls_dest_dir, exist_ok=True)
        shutil.copy2(item["cls_img_path"], os.path.join(cls_dest_dir, item["base_name"]))
        
        # B. Pose mapstructuur (zet class_id voor de kat op 0 voor single-class keypoint detectie)
        pose_img_dest = os.path.join(OUT_POSE, split_name, "images")
        pose_lbl_dest = os.path.join(OUT_POSE, split_name, "labels")
        os.makedirs(pose_img_dest, exist_ok=True)
        os.makedirs(pose_lbl_dest, exist_ok=True)
        shutil.copy2(item["pose_img_path"], os.path.join(pose_img_dest, item["base_name"]))
        
        lbl_filename = os.path.splitext(item["base_name"])[0] + ".txt"
        with open(os.path.join(pose_lbl_dest, lbl_filename), "w") as f:
            for line in item["pose_lines"]:
                parts = line.split()
                parts[0] = "0"  # Alles is 1 objectklasse ('cat') voor keypoint detectie
                f.write(" ".join(parts) + "\n")
                
        # C. Blinde testset (100 losse foto's voor je studiegenoot)
        if split_name == "test":
            shutil.copy2(item["cls_img_path"], os.path.join(OUT_BLIND, item["base_name"]))

# Maak schone data.yaml voor YOLO11n-pose
new_yaml = {
    "path": os.path.abspath(OUT_POSE),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "kpt_shape": pose_yaml.get("kpt_shape", [3, 3]),
    "names": {0: "cat"}
}
with open(os.path.join(OUT_POSE, "data.yaml"), "w") as f:
    yaml.dump(new_yaml, f, sort_keys=False)

print("Klaar! Alle mappen zijn aangemaakt:")
print(f"- {OUT_CLS} (Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])})")
print(f"- {OUT_POSE} (identieke splitsing + data.yaml)")
print(f"- {OUT_BLIND} ({len(splits['test'])} losse foto's om blind te labelen voor agreement %)")

import csv

# 6. Sla de exacte splitsing op in een CSV-bestand voor reproduceerbaarheid
csv_rows = [["split", "label", "filename"]]
for split_name in ["train", "val", "test"]:
    for label in ["tail_up", "not_tail_up"]:
        folder = os.path.join(OUT_CLS, split_name, label)
        for fname in sorted(os.listdir(folder)):
            csv_rows.append([split_name, label, fname])

with open("dataset_splits.csv", "w", newline="") as f:
    csv.writer(f).writerows(csv_rows)
print("- dataset_splits.csv opgeslagen voor reproduceerbaarheid")
