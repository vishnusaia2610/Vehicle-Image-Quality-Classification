import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from configs import config
from src.evaluation.evaluate_model import load_model, build_eval_loader, evaluate

model = load_model()
val_dataset = build_eval_loader(224)
eval_data = evaluate(model, val_dataset, threshold=config.THRESHOLD, verbose=False)

report = eval_data["report"]
classes = report["classes"]
precision = report["precision"]
recall = report["recall"]
f1 = report["f1_score"]

# 1) bar chart for class metrics
x = np.arange(len(classes))
width = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width, precision, width, label="Precision")
ax.bar(x, recall, width, label="Recall")
ax.bar(x + width, f1, width, label="F1")
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Per-class performance")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/eval_metrics.png", dpi=150)

# 2) confusion matrix heatmaps
for name, cm in [("blur", eval_data["cm_blur"]), ("low_light", eval_data["cm_low"])]:
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["good", name], yticklabels=["good", name], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} confusion matrix")
    plt.tight_layout()
    plt.savefig(f"outputs/cm_{name}.png", dpi=150)

# combined 4-way confusion
cm4 = np.array(eval_data["cm_combined"])
fig, ax = plt.subplots(figsize=(5, 5))
labels4 = ["good", "blur", "low_light", "both"]
sns.heatmap(cm4, annot=True, fmt="d", cmap="Reds", xticklabels=labels4, yticklabels=labels4, ax=ax)
ax.set_title("Combined 4-way confusion")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.tight_layout()
plt.savefig("outputs/cm_combined.png", dpi=150)

print("Saved graphs in outputs/")