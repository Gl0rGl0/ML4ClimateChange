import os
import matplotlib.pyplot as plt
import numpy as np

# Dati del benchmark dei modelli V2
models = [
    "Logistic\nRegression v2",
    "Decision Tree\n(depth=12)",
    "Random Forest\n(100 trees)",
    "SVM\n(RBF Kernel)",
    "PyTorch BiLSTM\n+ Attention",
    "PyTorch ResNet1D\n+ Self-Attention"
]
f1_std = [0.127, 0.453, 0.003, 0.018, 0.461, 0.476]
f1_opt = [0.515, 0.485, 0.452, 0.479, 0.509, 0.522]
pr_auc = [0.460, 0.374, 0.366, 0.402, 0.431, 0.469]
roc_auc = [0.795, 0.682, 0.729, 0.756, 0.787, 0.797]

x = np.arange(len(models))
width = 0.18

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(14, 6.8), dpi=300)

rects1 = ax.bar(x - 1.5*width, f1_opt, width, label='F1 Score @ Soglia Ottimale (Th.Opt)', color='#00E676', edgecolor='white', linewidth=0.8)
rects2 = ax.bar(x - 0.5*width, f1_std, width, label='F1 Score @ 0.5', color='#29B6F6', edgecolor='white', linewidth=0.8)
rects3 = ax.bar(x + 0.5*width, pr_auc, width, label='PR-AUC', color='#AB47BC', edgecolor='white', linewidth=0.8)
rects4 = ax.bar(x + 1.5*width, roc_auc, width, label='ROC-AUC', color='#FF7043', edgecolor='white', linewidth=0.8)

# Linea di baseline prevalenza casusale (0.201)
ax.axhline(0.201, color='#FFEA00', linestyle='--', linewidth=1.5, label='Baseline No-Skill (Prevalenza = 0.201)')

ax.set_ylabel('Score Metric (0 - 1)', fontsize=13, fontweight='bold', labelpad=10)
ax.set_title('Confronto Benchmark V2 (ResNet1D + Attention, BiLSTM, Feature Slopes & Threshold Tuning)', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10, fontweight='bold')
ax.legend(frameon=True, facecolor='#1E1E2E', edgecolor='#444', fontsize=10, loc='upper left')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', linestyle=':', alpha=0.3)

# Annotazioni sui valori di F1 Opt
for i, f_o in enumerate(f1_opt):
    ax.annotate(f"{f_o:.3f}", (x[i] - 1.5*width, f_o + 0.015), ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#00E676')

os.makedirs("results/figures/early_warning", exist_ok=True)
out_path = "results/figures/early_warning/models_v2_comparison_benchmark.png"
plt.tight_layout()
plt.savefig(out_path)
print(f"Grafico V2 salvato con successo in: {out_path}")
