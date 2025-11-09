import os
import pickle
import matplotlib.pyplot as plt
from glob import glob
from scipy.signal import savgol_filter

# 设置 matplotlib 风格
plt.style.use('seaborn-darkgrid')
os.makedirs("results/plots", exist_ok=True)

# 扫描 results 文件夹下所有 pkl
pkl_files = glob("results/*.pkl")
if not pkl_files:
    print("❌ 没有找到任何 .pkl 文件，请先训练并生成 metrics 文件")
    exit()

for pkl_path in pkl_files:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    
    train_losses = data['train_losses']
    val_losses = data['val_losses']
    val_bleus = data['val_bleus']

    epochs = list(range(1, len(train_losses)+1))

    # ---- Loss 对比图 ----
    plt.figure(figsize=(8,5))
    plt.plot(epochs, savgol_filter(train_losses, 5, 3), label='Train Loss', marker='o')
    plt.plot(epochs, savgol_filter(val_losses, 5, 3), label='Val Loss', marker='s')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve: {os.path.basename(pkl_path)}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/plots/loss_{os.path.basename(pkl_path).replace('.pkl','.png')}")
    plt.close()

    # ---- BLEU 曲线图 ----
    plt.figure(figsize=(8,5))
    plt.plot(epochs, [b*100 for b in val_bleus], label='Val BLEU', color='green', marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("BLEU (%)")
    plt.title(f"BLEU Curve: {os.path.basename(pkl_path)}")
    plt.ylim(0, max([b*100 for b in val_bleus]+[10]))  # BLEU 低时给点空间
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/plots/bleu_{os.path.basename(pkl_path).replace('.pkl','.png')}")
    plt.close()

    print(f"✅ Plots saved for {pkl_path}")
