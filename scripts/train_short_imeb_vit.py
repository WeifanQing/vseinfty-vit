import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, CLIPImageProcessor

from lib.datasets.image_caption_clip import Flickr30KCLIPDataset
from lib.imeb_vit_model import IMEBViTModel


csv_path = "/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr_annotations_30k.csv"
image_root = "/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr30k-images/flickr30k-images"
clip_path = "/home/scc/qingwf/hf_models/clip-vit-large-patch14"

save_dir = "/home/scc/qingwf/vse_infty-master/vse_infty-master/runs/imeb_vit_short"
os.makedirs(save_dir, exist_ok=True)

batch_size = 12
num_workers = 4

num_epochs = 5
log_every = 50
eval_every = 500
max_val_steps = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

image_processor = CLIPImageProcessor.from_pretrained(
    clip_path,
    local_files_only=True,
)

tokenizer = AutoTokenizer.from_pretrained(
    clip_path,
    local_files_only=True,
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


train_dataset = Flickr30KCLIPDataset(
    csv_path=csv_path,
    image_root=image_root,
    split="train",
    sample_one_caption_per_image=True,
)

val_split = "val"
val_dataset = Flickr30KCLIPDataset(
    csv_path=csv_path,
    image_root=image_root,
    split=val_split,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    collate_fn=collate_fn,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    collate_fn=collate_fn,
)

model = IMEBViTModel(
    clip_path=clip_path,
    embed_dim=1024,
    memory_items=20,
    margin=0.2,
    lambda_d=0.10,
    lambda_u=0.15,
).to(device)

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


def run_eval(model, loader, max_steps=20):
    model.eval()

    total_loss = 0.0
    total_rank = 0.0
    total_div = 0.0
    total_uni = 0.0
    count = 0

    with torch.no_grad():
        for step, batch in enumerate(loader):
            if step >= max_steps:
                break

            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(pixel_values, input_ids, attention_mask)

            total_loss += float(outputs["loss"].item())
            total_rank += float(outputs["ranking_loss"].item())
            total_div += float(outputs["diversity_loss"].item())
            total_uni += float(outputs["uniformity_loss"].item())
            count += 1

    if count == 0:
        return None

    return {
        "loss": total_loss / count,
        "ranking_loss": total_rank / count,
        "diversity_loss": total_div / count,
        "uniformity_loss": total_uni / count,
    }


print("device:", device)
print("train size:", len(train_dataset))
print("val size:", len(val_dataset))
print("clip param count:", len(clip_params))
print("imeb param count:", len(imeb_params))

global_step = 0
best_val_loss = 1e18

print("num epochs:", num_epochs)
print("batch size:", batch_size)

for epoch in range(1, num_epochs + 1):
    model.train()

    for batch in train_loader:
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(pixel_values, input_ids, attention_mask)
        loss = outputs["loss"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        global_step += 1

        if global_step % log_every == 0:
            print(
                f"[train] epoch={epoch} step={global_step} "
                f"loss={outputs['loss'].item():.6f} "
                f"rank={outputs['ranking_loss'].item():.6f} "
                f"div={outputs['diversity_loss'].item():.6f} "
                f"uni={outputs['uniformity_loss'].item():.6f}"
            )

        if global_step % eval_every == 0:
            metrics = run_eval(model, val_loader, max_steps=max_val_steps)
            if metrics is not None:
                print(
                    f"[val] epoch={epoch} step={global_step} "
                    f"loss={metrics['loss']:.6f} "
                    f"rank={metrics['ranking_loss']:.6f} "
                    f"div={metrics['diversity_loss']:.6f} "
                    f"uni={metrics['uniformity_loss']:.6f}"
                )

                ckpt = {
                    "epoch": epoch,
                    "step": global_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_metrics": metrics,
                }

                latest_path = os.path.join(save_dir, "checkpoint_latest.pth")
                torch.save(ckpt, latest_path)

                if metrics["loss"] < best_val_loss:
                    best_val_loss = metrics["loss"]
                    best_path = os.path.join(save_dir, "checkpoint_best.pth")
                    torch.save(ckpt, best_path)
                    print(f"[save] best checkpoint updated at epoch {epoch}, step {global_step}")

    metrics = run_eval(model, val_loader, max_steps=max_val_steps)
    if metrics is not None:
        print(
            f"[val-final] epoch={epoch} step={global_step} "
            f"loss={metrics['loss']:.6f} "
            f"rank={metrics['ranking_loss']:.6f} "
            f"div={metrics['diversity_loss']:.6f} "
            f"uni={metrics['uniformity_loss']:.6f}"
        )

        ckpt = {
            "epoch": epoch,
            "step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metrics": metrics,
        }

        latest_path = os.path.join(save_dir, "checkpoint_latest.pth")
        torch.save(ckpt, latest_path)

        if metrics["loss"] < best_val_loss:
            best_val_loss = metrics["loss"]
            best_path = os.path.join(save_dir, "checkpoint_best.pth")
            torch.save(ckpt, best_path)
            print(f"[save] best checkpoint updated at epoch {epoch}, step {global_step}")

print("done")