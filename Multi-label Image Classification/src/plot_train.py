import matplotlib.pyplot as plt
import pandas as pd  # 如果没装，用 pip install pandas。或者用自带的 csv 库
import os


def plot_from_csv():
    csv_path = "../logs/train_history.csv"

    if not os.path.exists(csv_path):
        print(f"错误：找不到 {csv_path}。请先运行 train.py 生成数据。")
        return

    # 读取数据
    data = pd.read_csv(csv_path)
    epochs = data['epoch']
    loss = data['loss']
    mAP = data['mAP']

    # --- 绘图逻辑保持不变 ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'r-o', label='Train Loss')
    plt.title('Training Loss Curve (Auto-updated)')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, mAP, 'b-o', label='Validation mAP')
    plt.axhline(y=0.8, color='g', linestyle='--')
    plt.title('Validation mAP Growth (Auto-updated)')
    plt.grid(True)

    plt.savefig('training_dynamics_auto.png')
    plt.show()


if __name__ == "__main__":
    plot_from_csv()