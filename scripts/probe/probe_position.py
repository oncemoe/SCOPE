import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import glob
import json
import argparse
import numpy as np
from tqdm import tqdm
import random
from torchtitan.tools.utils import set_seed

class PositionProbe(nn.Module):
    """
    https://aclanthology.org/2022.findings-emnlp.99.pdf
    论文中描述的探针结构：
    2-layer feed-forward ReLU network.
    """
    def __init__(self, input_dim, max_seq_len=1024, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_seq_len) # 多分类问题：0 ~ seq_len-1
        )

    def forward(self, x):
        return self.net(x)

def load_layer_data(data_dir, layer_idx, limit_batches=None):
    """
    从 output/batch_*/layer_X_hidden.pt 加载数据
    并生成对应的 Position Labels
    """
    files = sorted(glob.glob(os.path.join(data_dir, "batch_*", f"layer_{layer_idx}_hidden.pt")))
    print(f"Found {len(files)} files for Layer {layer_idx}")
    if limit_batches:
        files = files[:limit_batches]
    
    if not files:
        return None, None

    all_hiddens = []
    all_labels = []

    print(f"Loading data for Layer {layer_idx} from {len(files)} batches...")
    for f in files:
        # [batch_size, seq_len, hidden_dim]
        # 注意：这里需要 float32 进行训练，bfloat16 在简单 Linear 上可能会不稳定
        hidden = torch.load(f, map_location="cpu").float()
        
        # 展平 batch 维度: [batch_size * seq_len, hidden_dim]
        b_size, seq_len, dim = hidden.shape
        hidden = hidden.view(-1, dim)
        
        # 生成标签: 0, 1, 2, ..., seq_len-1, 重复 batch_size 次
        # label: [batch_size * seq_len]
        label = torch.arange(seq_len).repeat(b_size)
        
        all_hiddens.append(hidden)
        all_labels.append(label)

    # 合并所有 batch
    X = torch.cat(all_hiddens, dim=0) # [Total_Tokens, Hidden_Dim]
    y = torch.cat(all_labels, dim=0)  # [Total_Tokens]
    
    return X, y

def train_and_evaluate(args, layer_idx, input_dim):
    set_seed(42)
    device = args.device
    
    # 1. 加载数据
    X, y = load_layer_data(args.data_dir, layer_idx, args.limit_batches)
    if X is None:
        print(f"Skipping Layer {layer_idx}: No data found.")
        return None

    # 简单的 Train/Val 划分 (80/20)
    dataset_size = len(X)
    indices = torch.randperm(dataset_size)
    split = int(dataset_size * 0.8)
    
    train_idx, val_idx = indices[:split], indices[split:]
    
    # 创建 DataLoader
    train_ds = TensorDataset(X[train_idx], y[train_idx])
    val_ds = TensorDataset(X[val_idx], y[val_idx])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # 2. 初始化探针
    # max_seq_len 必须与你的数据 seq_len 一致
    max_seq_len = int(y.max().item()) + 1
    probe = PositionProbe(input_dim=input_dim, max_seq_len=max_seq_len, hidden_dim=input_dim*2).to(device)
    
    optimizer = optim.Adam(probe.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # 3. 训练循环
    probe.train()
    for epoch in range(args.epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            
            optimizer.zero_grad()
            logits = probe(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    # 4. 评估 (计算 MAD)
    probe.eval()
    absolute_errors = []
    pos_error_sum = torch.zeros(max_seq_len, device=device, dtype=torch.float32)
    pos_count = torch.zeros(max_seq_len, device=device)
    
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            logits = probe(bx)
            
            # 预测位置 = Logits 最大的索引
            preds = torch.argmax(logits, dim=1)
            
            # 计算绝对误差 |pred - true|
            abs_diff = torch.abs(preds - by).float()
            # absolute_errors.append(abs_diff.cpu())
            # 使用 scatter_add_ 根据 label (by) 将误差加到对应的位置桶中
            pos_error_sum.scatter_add_(0, by, abs_diff)
            pos_count.scatter_add_(0, by, torch.ones_like(by, dtype=torch.float))
    
    pos_avg_error = (pos_error_sum / pos_count.clamp(min=1)).cpu().tolist()
    global_mad = pos_error_sum.sum() / pos_count.sum()
    print(f"Layer {layer_idx} | MAD: {global_mad:.4f}")

    # all_errors = torch.cat(absolute_errors)
    #mad = torch.mean(all_errors.float()).item()
    #print(f"Layer {layer_idx} | MAD: {mad:.4f}")
    return pos_avg_error

"""
python run.py --config configs/probe_qwen_nano_scope.yaml && python run.py --config configs/probe_qwen_nano_rope.yaml 
for i in `seq 16 2 30`; do
python probe_position.py --data_dir outputs/probe_qwen_nano_scope/qwen-nano-1k-4b-scope-l$i-save-hidden --num_layers $i --epochs 5 --limit_batches 100 --output_file outputs/probe_qwen_nano_scope/scope-l$i.json
done
for i in `seq 16 2 30`; do
python probe_position.py --data_dir outputs/probe_qwen_nano_rope/qwen-nano-1k-4b-rope-l$i-save-hidden --num_layers $i --epochs 5 --limit_batches 100 --output_file outputs/probe_qwen_nano_rope/rope-l$i.json
done

ID=00
for fo in `ls outputs/probe_$ID/`; do
python probe_position.py --data_dir outputs/probe_$ID/$fo --epochs 5 --limit_batches 100 --output_file outputs/probe_$ID/$fo.json
done
"""
def main():
    """
    位置探针训练与评估脚本
    用法示例:
    python probe_position.py --data_dir outputs/probe_00/qwen-nano-1k-4b-rope-base-save-hidden --epochs 5 --limit_batches 100 --output_file outputs/qwen-nano-1k-4b-rope-base-probe_results.json
    python probe_position.py --data_dir outputs/probe_00/qwen-nano-1k-4b-scope-base-save-hidden --epochs 5 --limit_batches 100 --output_file outputs/qwen-nano-1k-4b-scope-base-probe_results.json

    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-rope-base-save-hidden --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-rope-base-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-rope-ssm-save-hidden --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-rope-ssm-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-probe_results.json

    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden-step-70000 --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-step-70000-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden-step-60000 --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-step-60000-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden-step-40000 --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-step-40000-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden-step-30000 --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-step-30000-probe_results.json
    python probe_position.py --data_dir outputs/probe_01/qwen3-2B-4k-40b-scope-base-save-hidden-step-20000 --epochs 20 --num_layers 32 --output_file outputs/qwen3-2B-4k-40b-scope-base-step-20000-probe_results.json
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Folder containing batch_* folders")
    parser.add_argument("--output_file", type=str, default="outputs/probe_results.json")
    parser.add_argument("--num_layers", type=int, default=16)
    parser.add_argument("--limit_batches", type=int, default=10, help="Use fewer batches to speed up")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    print(args)

    # 自动探测 hidden_dim
    # 读取第一个文件看看维度
    first_file = glob.glob(os.path.join(args.data_dir, "batch_0", "layer_0_hidden.pt"))[0]
    dummy = torch.load(first_file, map_location="cpu")
    hidden_dim = dummy.shape[-1]
    print(f"Detected Hidden Dimension: {hidden_dim}")

    results = {} # 只存 float MAD

    # 遍历层，layer0 is embedding layer
    for layer_idx in range(args.num_layers + 1):
        output = train_and_evaluate(args, layer_idx, input_dim=hidden_dim)
        if output is not None:
            results[layer_idx] = output

    # 保存结果
    # 1. 保存摘要文件 (原样覆盖，保持原文件名)
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Summary results saved to {args.output_file}")

if __name__ == "__main__":
    main()