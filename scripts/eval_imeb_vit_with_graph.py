import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, CLIPImageProcessor

from lib.datasets.image_caption_clip import Flickr30KCLIPDataset
from lib.imeb_vit_model import IMEBViTModel
from lib.imeb_loss import l2norm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv_path",
        type=str,
        default="/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr_annotations_30k.csv",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="/home/scc/qingwf/vse_infty-master/vse_infty-master/data/f30k/raw/flickr30k-images/flickr30k-images",
    )
    parser.add_argument(
        "--clip_path",
        type=str,
        default="/home/scc/qingwf/hf_models/clip-vit-large-patch14",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/home/scc/qingwf/vse_infty-master/vse_infty-master/runs/imeb_vit_short/checkpoint_best.pth",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
    )
    return parser.parse_args()


def collate_fn_builder(image_processor, tokenizer):
    def collate_fn(batch):
        images = [x["image"] for x in batch]
        captions = [x["caption"] for x in batch]
        img_ids = [int(x["img_id"]) for x in batch]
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
            "img_ids": img_ids,
            "filenames": filenames,
        }

    return collate_fn


def encode_dataset_with_graph(model, loader, device):
    model.eval()

    image_emb_dict = {}
    caption_embs = []
    caption_img_ids = []
    caption_texts = []

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model.forward_tokens(
                pixel_values,
                input_ids,
                attention_mask,
                use_cross_modal_graph=True,
                update_memory=False,
            )

            img_emb = l2norm(outputs["vision_fused"]).cpu()
            txt_emb = l2norm(outputs["text_fused"]).cpu()

            for i, img_id in enumerate(batch["img_ids"]):
                if img_id not in image_emb_dict:
                    image_emb_dict[img_id] = img_emb[i].clone()

            caption_embs.append(txt_emb)
            caption_img_ids.extend(batch["img_ids"])
            caption_texts.extend(batch["captions"])

    image_ids = sorted(image_emb_dict.keys())
    image_embs = torch.stack([image_emb_dict[i] for i in image_ids], dim=0)
    caption_embs = torch.cat(caption_embs, dim=0)

    return image_embs, image_ids, caption_embs, caption_img_ids, caption_texts


def compute_retrieval_metrics(image_embs, image_ids, caption_embs, caption_img_ids):
    sims = torch.matmul(image_embs, caption_embs.t()).numpy()

    img_id_to_index = {img_id: i for i, img_id in enumerate(image_ids)}

    ranks_i2t = []
    for i, img_id in enumerate(image_ids):
        inds = np.argsort(sims[i])[::-1]
        gt = [j for j, cid in enumerate(caption_img_ids) if cid == img_id]
        rank = min(np.where(np.isin(inds, gt))[0])
        ranks_i2t.append(rank + 1)

    ranks_i2t = np.array(ranks_i2t)
    i2t_r1 = 100.0 * np.mean(ranks_i2t <= 1)
    i2t_r5 = 100.0 * np.mean(ranks_i2t <= 5)
    i2t_r10 = 100.0 * np.mean(ranks_i2t <= 10)
    i2t_medr = float(np.median(ranks_i2t))
    i2t_meanr = float(np.mean(ranks_i2t))

    ranks_t2i = []
    sims_t = sims.T
    for j, img_id in enumerate(caption_img_ids):
        inds = np.argsort(sims_t[j])[::-1]
        gt = img_id_to_index[img_id]
        rank = int(np.where(inds == gt)[0][0])
        ranks_t2i.append(rank + 1)

    ranks_t2i = np.array(ranks_t2i)
    t2i_r1 = 100.0 * np.mean(ranks_t2i <= 1)
    t2i_r5 = 100.0 * np.mean(ranks_t2i <= 5)
    t2i_r10 = 100.0 * np.mean(ranks_t2i <= 10)
    t2i_medr = float(np.median(ranks_t2i))
    t2i_meanr = float(np.mean(ranks_t2i))

    rsum = i2t_r1 + i2t_r5 + i2t_r10 + t2i_r1 + t2i_r5 + t2i_r10

    return {
        "i2t": (i2t_r1, i2t_r5, i2t_r10, i2t_medr, i2t_meanr),
        "t2i": (t2i_r1, t2i_r5, t2i_r10, t2i_medr, t2i_meanr),
        "rsum": rsum,
        "num_images": len(image_ids),
        "num_captions": len(caption_img_ids),
    }


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt_path}")

    image_processor = CLIPImageProcessor.from_pretrained(
        args.clip_path,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.clip_path,
        local_files_only=True,
    )

    dataset = Flickr30KCLIPDataset(
        csv_path=args.csv_path,
        image_root=args.image_root,
        split=args.split,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_builder(image_processor, tokenizer),
    )

    model = IMEBViTModel(
        clip_path=args.clip_path,
        embed_dim=1024,
        memory_items=20,
        margin=0.2,
        lambda_d=0.10,
        lambda_u=0.15,
    ).to(device)

    ckpt = torch.load(args.ckpt_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    image_embs, image_ids, caption_embs, caption_img_ids, _ = encode_dataset_with_graph(model, loader, device)
    metrics = compute_retrieval_metrics(image_embs, image_ids, caption_embs, caption_img_ids)

    i2t = metrics["i2t"]
    t2i = metrics["t2i"]

    print("device:", device)
    print("split:", args.split)
    print("num_images:", metrics["num_images"])
    print("num_captions:", metrics["num_captions"])
    print("eval mode: with cross-modal graph ON, memory update OFF")
    print("Image to text: %.1f, %.1f, %.1f, %.1f, %.1f" % i2t)
    print("Text to image: %.1f, %.1f, %.1f, %.1f, %.1f" % t2i)
    print("Current rsum is %.1f" % metrics["rsum"])


if __name__ == "__main__":
    main()