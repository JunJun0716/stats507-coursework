"""Compare full fine-tuning and frozen-feature probes on a CUB-2011 subset."""

import argparse
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

GROUPS = {"gull": range(59, 67), "sparrow": range(113, 134),
          "vireo": range(151, 158), "warbler": range(158, 172)}
GROUP_BY_ID = {i: group for group, ids in GROUPS.items() for i in ids}
NUM_CLASSES = len(GROUP_BY_ID)
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
])


def metadata(root):
    specs = {
        "images": ["image_id", "path"],
        "image_class_labels": ["image_id", "class_id"],
        "train_test_split": ["image_id", "official_train"],
        "bounding_boxes": ["image_id", "x", "y", "w", "h"],
    }
    tables = [pd.read_csv(root / f"{name}.txt", sep=r"\s+", names=cols)
              for name, cols in specs.items()]
    rows = tables[0]
    for table in tables[1:]:
        if set(table.image_id) != set(rows.image_id):
            raise ValueError("Metadata files contain different image IDs.")
        rows = rows.merge(table, on="image_id", validate="one_to_one")
    rows = rows[rows.class_id.isin(GROUP_BY_ID)].copy()
    class_index = {class_id: index for index, class_id in enumerate(sorted(GROUP_BY_ID))}
    rows["label"] = rows.class_id.map(class_index)
    rows["group"] = rows.class_id.map(GROUP_BY_ID)
    rows["species"] = rows.path.str.split("/").str[0]
    if rows.isna().any().any() or len(rows) != 2958 or rows.official_train.sum() != 1499:
        raise ValueError("Unexpected metadata for the 50-category proposal subset.")
    return rows


class BirdImages(Dataset):
    def __init__(self, rows, root, cropped):
        self.rows = list(rows.itertuples(index=False))
        self.root = root
        self.cropped = cropped

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / "images" / row.path) as file:
            image = file.convert("RGB")
        if self.cropped:
            box = (max(0, round(row.x)), max(0, round(row.y)),
                   min(image.width, round(row.x + row.w)),
                   min(image.height, round(row.y + row.h)))
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f"Invalid box for image {row.image_id}: {box}")
            image = image.crop(box)
        return TRANSFORM(image), row.label


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def backbone(architecture):
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        dimension = model.fc.in_features
        model.fc = nn.Identity()
    else:
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        dimension = model.heads.head.in_features
        model.heads = nn.Identity()
    return model, dimension


@torch.inference_mode()
def infer(model, loader, device, features=False):
    model.eval()
    outputs, labels = [], []
    for images, label in loader:
        values = model(images.to(device))
        outputs.append((values if features else values.argmax(dim=1)).cpu().numpy())
        labels.append(label.numpy())
    return np.concatenate(outputs), np.concatenate(labels)


def fit(model, train, validation, device, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy, best_state, best_epoch = -1, None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for images, labels in train:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss_fn(scores, labels).backward()
            optimizer.step()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            total += len(labels)
        pred, truth = infer(model, validation, device)
        accuracy = accuracy_score(truth, pred)
        history.append({"epoch": epoch, "train_accuracy": correct / total,
                        "validation_accuracy": accuracy})
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_epoch, history


def summarize(output, metrics, predictions):
    keys = ["model", "image", "method"]
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "runs.csv", index=False)
    summary = metrics.groupby(keys)[["accuracy", "macro_f1", "within_group_error_share",
                                    "fit_seconds", "score_seconds"]].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(output / "summary.csv")
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(output / "predictions.csv", index=False)
    errors = pred[pred.label != pred.predicted]
    pairs = (errors.groupby(keys + ["true_species", "predicted_species"]).size()
             .rename("errors_across_seeds").reset_index())
    pairs.sort_values("errors_across_seeds", ascending=False).to_csv(
        output / "confusions.csv", index=False)
    for metric in ["accuracy", "macro_f1"]:
        mean = summary[f"{metric}_mean"].unstack("method")
        sd = summary[f"{metric}_std"].unstack("method").fillna(0)
        ax = mean.plot.bar(yerr=sd, capsize=3, rot=15, figsize=(7.3, 3.5))
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_ylim(0, 1)
        ax.set_xlabel("Model and image condition")
        ax.figure.tight_layout()
        ax.figure.savefig(output / f"{metric}.pdf")
        plt.close(ax.figure)
    comparisons = [
        ("crop_minus_full", ["model", "method", "seed"], "image", "crop", "full"),
        ("finetune_minus_probe", ["model", "image", "seed"], "method", "finetune", "probe"),
        ("vit_minus_resnet", ["image", "method", "seed"], "model", "vit_b_16", "resnet18"),
    ]
    for name, index, factor, left, right in comparisons:
        wide = metrics.pivot(index=index, columns=factor, values=["accuracy", "macro_f1"])
        if left in wide.columns.get_level_values(1) and right in wide.columns.get_level_values(1):
            wide.xs(left, level=1, axis=1).sub(wide.xs(right, level=1, axis=1)).to_csv(
                output / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--models", nargs="+", choices=["resnet18", "vit_b_16"],
                        default=["resnet18", "vit_b_16"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and batch size and distinct seeds.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a new output folder to preserve previous results.")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    rows = metadata(args.data)
    train_pool = rows[rows.official_train == 1].reset_index(drop=True)
    test = rows[rows.official_train == 0].reset_index(drop=True)
    names = rows.drop_duplicates("label").set_index("label").species.to_dict()
    groups = rows.drop_duplicates("label").set_index("label").group.to_dict()
    metrics, predictions, histories = [], [], []
    for arch in args.models:
        for image_type in ["full", "crop"]:
            cropped = image_type == "crop"
            feature_net, dimension = backbone(arch)
            feature_net.to(device)
            pool_loader = DataLoader(BirdImages(train_pool, args.data, cropped), args.batch_size)
            test_loader = DataLoader(BirdImages(test, args.data, cropped), args.batch_size)
            start = time.perf_counter()
            pool_features, pool_labels = infer(feature_net, pool_loader, device, features=True)
            extraction = time.perf_counter() - start
            start = time.perf_counter()
            test_features, truth = infer(feature_net, test_loader, device, features=True)
            test_extraction = time.perf_counter() - start
            del feature_net
            for seed in args.seeds:
                set_seed(seed)
                train_idx, val_idx = train_test_split(np.arange(len(train_pool)),
                    test_size=.2, stratify=pool_labels, random_state=seed)
                run = {"model": arch, "image": image_type, "seed": seed}
                probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                start = time.perf_counter()
                probe.fit(pool_features[train_idx], pool_labels[train_idx])
                probe_fit = time.perf_counter() - start
                start = time.perf_counter()
                probe_pred = probe.predict(test_features)
                probe_score = time.perf_counter() - start
                train = DataLoader(BirdImages(train_pool.iloc[train_idx], args.data, cropped),
                                   args.batch_size, shuffle=True)
                validation = DataLoader(BirdImages(train_pool.iloc[val_idx], args.data, cropped),
                                        args.batch_size)
                encoder, _ = backbone(arch)
                model = nn.Sequential(encoder, nn.Linear(dimension, NUM_CLASSES)).to(device)
                start = time.perf_counter()
                epoch, history = fit(model, train, validation, device, args.epochs)
                fine_fit = time.perf_counter() - start
                histories.extend(dict(run, **item) for item in history)
                start = time.perf_counter()
                fine_pred, fine_truth = infer(model, test_loader, device)
                fine_score = time.perf_counter() - start
                assert np.array_equal(truth, fine_truth)
                del model, encoder
                for method, pred, fit_seconds, score_seconds, best_epoch in [
                    ("probe", probe_pred, probe_fit, probe_score, None),
                    ("finetune", fine_pred, fine_fit, fine_score, epoch),
                ]:
                    frame = test[["image_id", "label", "species", "group"]].copy()
                    frame = frame.rename(columns={"species": "true_species"})
                    frame["predicted"] = pred
                    frame["predicted_species"] = frame.predicted.map(names)
                    frame["predicted_group"] = frame.predicted.map(groups)
                    errors = frame[frame.label != frame.predicted]
                    row = dict(run, method=method, accuracy=accuracy_score(truth, pred),
                               macro_f1=f1_score(truth, pred, average="macro"),
                               within_group_error_share=(errors.group == errors.predicted_group).mean(),
                               best_epoch=best_epoch, fit_seconds=fit_seconds,
                               score_seconds=score_seconds,
                               probe_train_feature_seconds=extraction if method == "probe" else None,
                               probe_test_feature_seconds=test_extraction if method == "probe" else None)
                    metrics.append(row)
                    predictions.append(frame.assign(**run, method=method))
                    cm = confusion_matrix(truth, pred, labels=range(NUM_CLASSES))
                    np.save(output_matrix_path(args.out, run, method), cm)
                    pd.DataFrame(metrics).to_csv(args.out / "runs.csv", index=False)
                    print(f"{arch} {image_type} {seed} {method}: {row['accuracy']:.3f}", flush=True)
    pd.DataFrame(histories).to_csv(args.out / "training_history.csv", index=False)
    summarize(args.out, metrics, predictions)


def output_matrix_path(output, run, method):
    return output / f"cm_{run['model']}_{run['image']}_{run['seed']}_{method}.npy"


if __name__ == "__main__":
    main()
