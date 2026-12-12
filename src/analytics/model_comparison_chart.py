from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


import matplotlib.pyplot as plt
import numpy as np
import os

# Model evaluation results
models = ["Random Forest", "Decision Tree"]

accuracy = [0.4421, 0.4063]
precision = [0.4003, 0.3512]
recall = [0.4421, 0.4063]
f1_score = [0.3397, 0.3634]

# Prepare chart
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

rf_values = [accuracy[0], precision[0], recall[0], f1_score[0]]
dt_values = [accuracy[1], precision[1], recall[1], f1_score[1]]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, rf_values, width, label="Random Forest")
plt.bar(x + width/2, dt_values, width, label="Decision Tree")

plt.title("Forest Fire Classification - Model Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.xticks(x, metrics)
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

os.makedirs("visualizations", exist_ok=True)

plt.savefig(
    "visualizations/model_comparison.png",
    dpi=300
)

plt.show()

print("Model comparison chart saved successfully!")
