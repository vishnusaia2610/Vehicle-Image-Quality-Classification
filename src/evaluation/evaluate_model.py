import os
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report

from src.datasets.vehicle_dataset import VehicleDataset
from src.models.resnet_model import build_model
from src.utils.transforms import get_val_transforms
from src.utils.latency import measure_latency
from configs import config


def build_eval_loader(image_size, batch_size=32):
    transform = torch.nn.Sequential() 
    val_ds = VehicleDataset(config.DATA_DIR, "Val", get_val_transforms())
    if image_size != config.IMAGE_SIZE:
        from torchvision import transforms
        val_ds = VehicleDataset(config.DATA_DIR, "Val", transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ]))
    return val_ds


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
    model.to(config.DEVICE)
    model.eval()
    return model


def evaluate(model, dataset, threshold=0.5, verbose=True):
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    all_true = []
    all_pred = []
    all_prob = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(config.DEVICE)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            pred = (probs >= threshold).astype(int)

            all_true.append(labels.numpy().astype(int))
            all_pred.append(pred)
            all_prob.append(probs)

    all_true = np.vstack(all_true)
    all_pred = np.vstack(all_pred)
    all_prob = np.vstack(all_prob)

    avg_precision, avg_recall, avg_f1, avg_support = precision_recall_fscore_support(
        all_true, all_pred, average=None, zero_division=0
    )
    report = {
        "classes": ["blur", "low_light"],
        "precision": avg_precision.tolist(),
        "recall": avg_recall.tolist(),
        "f1_score": avg_f1.tolist(),
        "support": avg_support.tolist(),
    }

    # per class confusion matrices
    cm_blur = confusion_matrix(all_true[:, 0], all_pred[:, 0])
    cm_low = confusion_matrix(all_true[:, 1], all_pred[:, 1])

    # 4-way combined confusion via bit encoding
    combined_true = all_true[:, 0] * 1 + all_true[:, 1] * 2
    combined_pred = all_pred[:, 0] * 1 + all_pred[:, 1] * 2
    cm_combined = confusion_matrix(combined_true, combined_pred, labels=[0, 1, 2, 3])

    if verbose:
        print("\n=== quantitative evaluation ===")
        print(classification_report(all_true, all_pred, target_names=["blur", "low_light"], zero_division=0))
        print("Blur confusion matrix (0=good,1=blur):\n", cm_blur)
        print("Low-light confusion matrix (0=good,1=low-light):\n", cm_low)
        print("Combined 4-way confusion matrix (0=good,1=blur,2=low_light,3=both):\n", cm_combined)

    return {
        "y_true": all_true,
        "y_pred": all_pred,
        "y_prob": all_prob,
        "report": report,
        "cm_blur": cm_blur,
        "cm_low": cm_low,
        "cm_combined": cm_combined,
    }


def measure_inference_latency(model, dataset, size):
    # measure batched forward pass time on a small subset
    imgs, _ = zip(*[dataset[i] for i in range(min(16, len(dataset)))] )
    batch = torch.stack(imgs).to(config.DEVICE)

    def fn():
        with torch.no_grad():
            _ = model(batch)

    return measure_latency(fn, runs=30)


def analyze_failed_examples(dataset, eval_data, top_k=5, threshold=0.5):
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    y_prob = eval_data["y_prob"]

    errors = []
    for idx in range(len(y_true)):
        if not np.array_equal(y_true[idx], y_pred[idx]):
            diff = np.sum(np.abs(y_true[idx] - y_pred[idx]))
            errors.append((diff, idx))

    errors.sort(reverse=True)
    selected = errors[:top_k]

    details = []
    for _, idx in selected:
        path, _ = dataset.samples[idx]
        true_label = y_true[idx]
        prob = y_prob[idx]
        pred = y_pred[idx]
        details.append({
            "index": idx,
            "path": path,
            "true": true_label.tolist(),
            "pred": pred.tolist(),
            "prob": prob.tolist(),
            "type": "blur" if (true_label[0] == 1 or pred[0] == 1) else "low_light"
        })

    return details


def analyze_edge_cases(eval_data, threshold=0.5, tol=0.1):
    y_prob = eval_data["y_prob"]
    borderline = []
    for idx, prob in enumerate(y_prob):
        if any(abs(p - threshold) <= tol for p in prob):
            borderline.append((idx, prob.tolist()))

    return borderline[:10]


def analyze_classification_decisions(dataset, eval_data, threshold=0.5, top_k=10):
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    y_prob = eval_data["y_prob"]

    good_rejected = []
    bad_accepted = []

    for idx in range(len(y_true)):
        true = y_true[idx]
        pred = y_pred[idx]
        prob = y_prob[idx]

        is_good = true[0] == 0 and true[1] == 0
        is_bad = not is_good
        is_rejected = pred[0] == 1 or pred[1] == 1
        is_accepted = pred[0] == 0 and pred[1] == 0

        if is_good and is_rejected:
            reasons = []
            if prob[0] >= threshold:
                reasons.append(f"blur prob {prob[0]:.3f}>=threshold")
            if prob[1] >= threshold:
                reasons.append(f"low_light prob {prob[1]:.3f}>=threshold")
            if not reasons:
                reasons.append("near threshold on one or both classes")
            path, _ = dataset.samples[idx]
            good_rejected.append({
                "index": idx,
                "path": path,
                "true": true.tolist(),
                "pred": pred.tolist(),
                "prob": prob.tolist(),
                "reason": "; ".join(reasons),
            })

        if is_bad and is_accepted:
            reasons = []
            if prob[0] < threshold:
                reasons.append(f"blur prob {prob[0]:.3f}<threshold")
            if prob[1] < threshold:
                reasons.append(f"low_light prob {prob[1]:.3f}<threshold")
            path, _ = dataset.samples[idx]
            bad_accepted.append({
                "index": idx,
                "path": path,
                "true": true.tolist(),
                "pred": pred.tolist(),
                "prob": prob.tolist(),
                "reason": "; ".join(reasons),
            })

    return {
        "good_rejected": good_rejected[:top_k],
        "bad_accepted": bad_accepted[:top_k],
    }


def main():
    model = load_model()

    # 1) quantitative on validation set at 224
    val_dataset_224 = build_eval_loader(224)
    eval_224 = evaluate(model, val_dataset_224, threshold=config.THRESHOLD)

    # 2) latency
    latency_224 = measure_inference_latency(model, val_dataset_224, size=224)
    X = torch.randn((1, 3, 224, 224), device=config.DEVICE)
    def single_forward():
        with torch.no_grad():
            _ = model(X)
    single_image_latency_224 = measure_latency(single_forward, runs=100)

    # 3) evaluate 512 if desired
    val_dataset_512 = build_eval_loader(512)
    eval_512 = evaluate(model, val_dataset_512, threshold=config.THRESHOLD, verbose=False)
    latency_512 = measure_inference_latency(model, val_dataset_512, size=512)

    # 4) introspection
    failed = analyze_failed_examples(val_dataset_224, eval_224, top_k=5, threshold=config.THRESHOLD)
    borderline = analyze_edge_cases(eval_224, threshold=config.THRESHOLD, tol=0.08)
    decision_issues = analyze_classification_decisions(val_dataset_224, eval_224, threshold=config.THRESHOLD, top_k=10)

    print("\n=== latency ===")
    print(f"Batch throughput 224x224: {latency_224:.4f}s per batch (approx {1/latency_224:.1f} batches/s)")
    print(f"Single-image forward 224x224: {single_image_latency_224*1000:.2f}ms")
    print(f"Batch throughput 512x512: {latency_512:.4f}s per batch")

    print("\n=== failure examples (first 5 misclassifications) ===")
    for i, ex in enumerate(failed, 1):
        print(f"{i}. {ex['path']} true={ex['true']} pred={ex['pred']} prob={ex['prob']}")

    print("\n=== edge case candidates: borderline class probabilities ===")
    for idx, p in borderline:
        path, _ = val_dataset_224.samples[idx]
        print(f"idx={idx} path={path} prob={p}")

    # save report summary
    out_summary = {
        "eval_224": eval_224["report"],
        "latency": {
            "224_batch_(16)": latency_224,
            "224_single": single_image_latency_224,
            "512_batch_(16)": latency_512,
        },
        "confusion_matrix": {
            "blur": eval_224["cm_blur"].tolist(),
            "low_light": eval_224["cm_low"].tolist(),
            "combined": eval_224["cm_combined"].tolist(),
        },
        "failures": failed,
        "edge_cases": borderline,
        "classification_decision_issues": decision_issues,
    }

    import json
    with open("outputs/evaluation_report.json", "w") as f:
        json.dump(out_summary, f, indent=2)

    print("\nWrote outputs/evaluation_report.json")


if __name__ == "__main__":
    main()
