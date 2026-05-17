import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
import sys

# 确保在 src 目录下运行时能找到同级文件
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 直接导入同级目录下的模块
from config import Config
from dataset_voc import get_dataloader
from model import get_model
from metrics import calculate_mAP


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc="Training")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        # # --- 在这里插入标签平滑代码 ---
        # if Config.SMOOTHING > 0:
        #     # 这里的 labels 从 [0, 1] 变成 [0.05, 0.95]，防止模型产生过拟合的“过度自信”
        #     labels = labels * (1.0 - Config.SMOOTHING) + 0.5 * Config.SMOOTHING
        # # ----------------------------
        optimizer.zero_grad()

        # 针对 4060 Ti 的混合精度训练
        with autocast(enabled=Config.USE_AMP):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    return running_loss / len(loader)


def validate(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validating"):
            imgs = imgs.to(device)
            # 多标签分类需要经过 Sigmoid 转化为 0-1 的概率
            outputs = torch.sigmoid(model(imgs))

            all_labels.append(labels.cpu())
            all_preds.append(outputs.cpu())

    # 将列表转换为巨大的 Tensor，然后转成 numpy 给 sklearn 使用
    y_true = torch.cat(all_labels).numpy()
    y_scores = torch.cat(all_preds).numpy()

    return calculate_mAP(y_true, y_scores)


def main():
    history = []
    log_file = "../logs/train_history.csv"  # 建议放在根目录，方便分析脚本读取
    # --- 0. 环境准备 ---
    device = torch.device(Config.DEVICE)
    if not os.path.exists(Config.CHECKPOINT_DIR):
        os.makedirs(Config.CHECKPOINT_DIR)

    # --- 1. 加载数据与模型 ---
    print("正在准备数据加载器...")
    train_loader = get_dataloader('train')
    val_loader = get_dataloader('val')

    print(f"正在加载 MobileNetV2 模型 (类别数: {Config.NUM_CLASSES})...")
    model = get_model()  # 确保你的 model.py 里有这个函数

    # --- 2. 算力适配验证 (文档硬性要求) ---
    print("\n" + "=" * 30)
    print("正在执行算力适配验证...")
    torch.cuda.reset_peak_memory_stats()

    # 模拟一次前向传播
    dummy_input = torch.randn(Config.BATCH_SIZE, 3, 224, 224).to(device)
    with autocast(enabled=Config.USE_AMP):
        _ = model(dummy_input)

    peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"当前 BatchSize: {Config.BATCH_SIZE}")

    current_mem = torch.cuda.memory_allocated() / 1024 ** 2

    # 2. 这里的“峰值”才是最重要的指标（项目文档要求的验证项）
    peak_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

    print(f"当前实际占用: {current_mem:.2f} MB")
    print(f"历史峰值占用: {peak_mem:.2f} MB")

    if peak_mem > 6553:
        print("警告：显存占用过高，请调小 Config.BATCH_SIZE")
    else:
        print("显存校验通过！")
    print("=" * 30 + "\n")

    # --- 3. 定义损失函数、优化器与策略 ---
    # 多标签分类必用 BCEWithLogitsLoss
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LR)
    # optimizer = optim.SGD(model.parameters(), lr=0.01)
    # 学习率调度：余弦退火 (文档推荐策略)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.EPOCHS)
    scaler = GradScaler(enabled=Config.USE_AMP)

    # --- 4. 训练主循环 ---
    best_map = 0.0
    for epoch in range(Config.EPOCHS):
        print(f"Epoch {epoch + 1}/{Config.EPOCHS}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        scheduler.step()

        val_map = validate(model, val_loader, device)
        history.append(f"{epoch + 1},{train_loss:.4f},{val_map:.4f}\n")
        with open(log_file, "w") as f:
            f.write("epoch,loss,mAP\n")  # 写入表头
            f.writelines(history)
        print(f"Epoch {epoch + 1} 总结: Loss = {train_loss:.4f} | mAP = {val_map:.4f}")

        # 保存表现最好的模型
        if val_map > best_map:
            best_map = val_map
            save_path = os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"--- 发现更好的模型，已保存至 {save_path} ---")

        print("-" * 20)

    print(f"\n训练结束！最高 mAP: {best_map:.4f}")


if __name__ == "__main__":
    main()