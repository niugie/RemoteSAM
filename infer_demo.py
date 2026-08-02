#!/usr/bin/env python3
"""仓库内推理脚本：python infer_demo.py [image.jpg]"""
import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "REMOTESAM_BERT",
    os.path.join(ROOT, "pretrained_weights", "bert-base-uncased"),
)

import cv2
import torch
from tasks.code.model import RemoteSAM, init_demo_model

img_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "assets", "demo.jpg")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
ckpt = os.path.join(ROOT, "pretrained_weights", "checkpoint.pth")
if not os.path.isfile(ckpt):
    ckpt = os.path.join(ROOT, "pretrained_weights", "RemoteSAMv1.pth")

print("device:", device)
print("ckpt:", ckpt)
print("image:", img_path)

model = init_demo_model(ckpt, device)
model = RemoteSAM(model, device, use_EPOC=False)

image_bgr = cv2.imread(img_path)
if image_bgr is None:
    raise FileNotFoundError(img_path)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

out_dir = os.path.join(ROOT, "outputs_infer")
os.makedirs(out_dir, exist_ok=True)
stem = os.path.splitext(os.path.basename(img_path))[0]

result = model.semantic_seg(image=image_rgb, classnames=["airplane", "vehicle"])
for name, mask in result.items():
    path = os.path.join(out_dir, f"{stem}_sem_{name}.png")
    cv2.imwrite(path, (mask.astype("uint8") * 255))
    print("saved", path)

mask = model.referring_seg(image=image_rgb, sentence="the airplane on the right")
path = os.path.join(out_dir, f"{stem}_ref_airplane.png")
cv2.imwrite(path, (mask.astype("uint8") * 255))
print("saved", path)
print("DONE")
