import os
import matplotlib.pyplot as plt
import numpy as np

# Dati del benchmark dei 6 modelli
models = [
    "Logistic\nRegression",
    "Decision Tree\n(depth=10)",
    "Random Forest\n(100 trees)",
    "SVM\n(RBF Kernel)",
    "PyTorch LSTM\nClassifier",
    "PyTorch 1D-CNN\nClassifier"
]
pr_auc = [0.461, 0.398, 0.379, 0.400, 0.500, 0.490]
roc_auc = [0.795, 0.711, 0.735, 0.760, 0.804, 0.802]
recall = [0.071, 0.740, 0.004, 0.004, 0.887, 0.918]
f1 = [0.127, 0.452, 0.007, 0.009, 0.469, 0.451]

x = np.arange(len(models))
width = 0.18

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(13.5, 6.5), dpi=300)

rects1 = ax.bar(x - 1.5*width, pr_auc, width, label='PR-AUC (Metric Key)', color='#00E676', edgecolor='white', linewidth=0.8)
rects2 = ax.bar(x - 0.5*width, roc_auc, width, label='ROC-AUC', color='#29B6F6', edgecolor='white', linewidth=0.8)
rects3 = ax.bar(x + 0.5*width, recall, width, label='Recall@0.5', color='#FF7043', edgecolor='white', linewidth=0.8)
rects4 = ax.bar(x + 1.5*width, f1, width, label='F1 Score@0.5', color='#AB47BC', edgecolor='white', linewidth=0.8)

# Linea di baseline prevalenza casusale (0.201)
ax.axhline(0.201, color='#FFEA00', linestyle='--', linewidth=1.5, label='Baseline No-Skill (Prevalenza = 0.201)')

ax.set_ylabel('Score Metric (0 - 1)', fontsize=13, fontweight='bold', labelpad=10)
ax.set_title('Confronto Benchmark 6 Modelli ML — Early-Warning Ondate di Calore Capitanata (LEAD +3 gg)', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10.5, fontweight='bold')
ax.legend(frameon=True, facecolor='#1E1E2E', edgecolor='#444', fontsize=10.5, loc='upper left')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', linestyle=':', alpha=0.3)

# Annotazioni sui valori top di LSTM e 1D-CNN
for i, (p, r, rec, f) in enumerate(zip(pr_auc, roc_auc, recall, f1)):
    ax.annotate(f"{p:.3f}", (x[i] - 1.5*width, p + 0.015), ha='center', va='bottom', fontsize=8, fontweight='bold', color='#00E676')
    ax.annotate(f"{r:.3f}", (x[i] - 0.5*width, r + 0.015), ha='center', va='bottom', fontsize=8, fontweight='bold', color='#29B6F6')

os.makedirs("results/figures/early_warning", exist_ok=True)
out_path = "results/figures/early_warning/models_comparison_benchmark.png"
plt.tight_layout()
plt.savefig(out_path)
print(f"Grafico salvato con successo in: {out_path}")
