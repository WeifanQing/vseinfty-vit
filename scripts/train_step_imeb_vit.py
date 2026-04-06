import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, CLIPImageProcessor

from lib.datasets.image_caption_clip import Flickr30KCLIPDataset
from lib.imeb_vit_model import IMEBViTModel


csv_path = "/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr_annotations_30k.csv"
image_root = "/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr30k-images/flickr30k-images"
clip_path = "/home/scc/qingwf/hf_models/clip-vit-large-patch14"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

image_processor = CLIPImageProcessor.from_pretrained(
    clip_path,
    local_files_only=True,
)

tokenizer = AutoTokenizer.from_pretrained(
    clip_path,
    local_files_only=True,
)

dataset = Flickr30KCLIPDataset(
    csv_path=csv_path,
    image_root=image_root,
    split="train",
)


def collate_fn(batch):
    images = [x["image"] for x in batch]
    captions = [x["caption"] for x in batch]
    filenames = [x["filename"] for x in batch]

    image_inputs = image_processor(images=images, return_tensors="pt")
    text_inputs = tokenizer(
        captions,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    return {
        "pixel_values": image_inputs["pixel_values"],
        "input_ids": text_inputs["input_ids"],
        "attention_mask": text_inputs["attention_mask"],
        "captions": captions,
        "filenames": filenames,
    }


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn,
)

batch = next(iter(loader))

pixel_values = batch["pixel_values"].to(device)
input_ids = batch["input_ids"].to(device)
attention_mask = batch["attention_mask"].to(device)

model = IMEBViTModel(
    clip_path=clip_path,
    embed_dim=1024,
    memory_items=20,
    margin=0.2,
).to(device)

model.train()

clip_params = []
imeb_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue

    if name.startswith("vision_encoder") or name.startswith("text_encoder"):
        clip_params.append(param)
    else:
        imeb_params.append(param)

optimizer = torch.optim.Adam(
    [
        {"params": clip_params, "lr": 1e-6},
        {"params": imeb_params, "lr": 3e-5},
    ]
)
print("clip param count:", len(clip_params))
print("imeb param count:", len(imeb_params))

outputs = model(pixel_values, input_ids, attention_mask)
loss_before = outputs["loss"]

optimizer.zero_grad()
loss_before.backward()
optimizer.step()

with torch.no_grad():
    outputs_after = model(pixel_values, input_ids, attention_mask)
    loss_after = outputs_after["loss"]

print("device:", device)
print("pixel_values shape:", tuple(pixel_values.shape))
print("input_ids shape:", tuple(input_ids.shape))
print("attention_mask shape:", tuple(attention_mask.shape))
print("vision fused shape:", tuple(outputs["vision_fused"].shape))
print("text fused shape:", tuple(outputs["text_fused"].shape))
print("scores shape:", tuple(outputs["scores"].shape))
print("loss before:", float(loss_before.item()))
print("loss after:", float(loss_after.item()))
print("sample filenames:", batch["filenames"][:4])
print("sample captions:", batch["captions"][:4])
print("ranking loss:", float(outputs["ranking_loss"].item()))
print("diversity loss:", float(outputs["diversity_loss"].item()))
print("uniformity loss:", float(outputs["uniformity_loss"].item()))