# niah_worker.py
import argparse
import json
import os
import glob
import numpy as np
import pandas as pd
import random
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import matplotlib.font_manager as font_manager
from torchtitan.tools.utils import set_seed

# 引入你的补丁文件
from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence
)
import torchtitan.inference.modeling as monkey_patches

import re

def extract_ssm_config_flexible(path):
    # 匹配 ss 后面跟着非斜杠字符（可以包含字母、数字、下划线、连字符等）
    pattern = r'ssm([a-zA-Z0-9_\-]+)'
    match = re.search(pattern, path)
    if match:
        return "ssm" + match.group(1)
    return None

# === 实验配置 ===
NEEDLE_TEMPLATE = "\nThe special pass key is: {}. \n"
QUESTION_TEMPLATE = "\nWhat is the special pass key?\n"
FINAL_CONTEXT_LENGTH_BUFFER = 100 # 为问题和回复预留的空间

def generate_random_needle():
    """生成一个随机的 4-6 位数字 passkey"""
    passkey = str(random.randint(1000, 999999))
    needle = NEEDLE_TEMPLATE.format(passkey)
    return needle, passkey

def set_paper_style():
    params = {
        "font.family": "serif",
        "mathtext.fontset": "stix",  # 公式字体风格
        "pdf.fonttype": 42,          # 关键：生成 TrueType 字体，避免 Type 3 报错
        "ps.fonttype": 42,
        "figure.figsize": (6, 3.5),    # 设定适合论文单栏或双栏的大小
        "axes.grid": False,           # 默认开启网格
        "grid.alpha": 0.3,            # 网格淡一点
        "font.size": 16,
        "axes.labelsize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    font_path = './assets/Times_New_Roman.ttf'
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)        
        params['font.serif'] = ['Times New Roman']
    plt.rcParams.update(params)


def read_haystack_directory(haystack_dir, max_context_length, tokenizer):
    """
    读取目录下的txt文件，并循环拼接直到超过最大上下文长度
    """
    context = ""
    # 获取目录下所有txt
    files = glob.glob(os.path.join(haystack_dir, "*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {haystack_dir}")
    
    # 为了防止无限循环，先读一遍所有文件
    full_corpus = ""
    for file in sorted(files):
        with open(file, 'r', encoding='utf-8', errors='ignore') as f:
            full_corpus += f.read() + "\n"
    
    # 估算token数量 (用字符数粗略估算加快速度，或者精确编码)
    # 这里为了严谨，我们直接拼接到足够长
    current_token_count = 0
    while current_token_count < max_context_length:
        context += full_corpus
        # 粗略检查，避免每次都tokenize太慢
        if len(context) > max_context_length * 4: 
             # 只有文本够长了才做精确check
             tokens = tokenizer.encode(context, add_special_tokens=False)
             current_token_count = len(tokens)
    
    return context


def insert_needle(tokenizer, context, needle, context_length, depth_percent):
    """
    完全复刻原版逻辑：
    1. Tokenize 整个 context
    2. 截断到 (目标长度 - needle长度 - buffer)
    3. 在指定深度插入
    4. 修正插入点到最近的句号(.)，保证自然衔接
    """
    tokens_needle = tokenizer.encode(needle, add_special_tokens=False)
    tokens_context = tokenizer.encode(context, add_special_tokens=False)

    # 减去 Buffer (给 Prompt 里的 System/User 指令和 Answer 留位置)
    effective_length = context_length - FINAL_CONTEXT_LENGTH_BUFFER
    
    # 截断 Context 以便塞入 Needle
    if len(tokens_context) + len(tokens_needle) > effective_length:
        tokens_context = tokens_context[:effective_length - len(tokens_needle)]

    if depth_percent == 100:
        # 如果是 100%，直接拼在最后
        tokens_new_context = tokens_context + tokens_needle
    else:
        # 计算插入位置
        insertion_point = int(len(tokens_context) * (depth_percent / 100))
        
        # === 核心逻辑：寻找句子边界 ===
        # 寻找最近的句号 '.' 对应的 token id
        # 注意：不同 tokenizer '.' 的 id 不同，有的可能是 ' .'
        period_tokens = tokenizer.encode(".", add_special_tokens=False)
        if not period_tokens:
             period_tokens = tokenizer.encode("a.", add_special_tokens=False)[-1:]
        
        # 向前回溯找到最近的句号
        # 这样不会把 needle 插在一个单词的一半，或者半句话中间
        tokens_new_context = tokens_context[:insertion_point]
        while tokens_new_context and tokens_new_context[-1] not in period_tokens:
            insertion_point -= 1
            tokens_new_context = tokens_context[:insertion_point]
            # 保护机制：如果回溯太多（例如超过500个token都没句号），就强制插在原位
            if len(tokens_context) * (depth_percent / 100) - insertion_point > 500:
                insertion_point = int(len(tokens_context) * (depth_percent / 100))
                tokens_new_context = tokens_context[:insertion_point]
                break

        # 拼接： 前半段 + Needle + 后半段
        tokens_new_context = tokens_context[:insertion_point] + tokens_needle + tokens_context[insertion_point:]

    # 解码回字符串
    new_context = tokenizer.decode(tokens_new_context)
    return new_context


def plot_heatmap(df, output_img_path, title, train_limit=None):
    """
    使用自定义配色和特定样式绘制热力图
    """
    # 准备数据透视表
    pivot_table = df.pivot_table(index="Depth Percent", columns="Context Length", values="Score", aggfunc='mean')
    
    avg_acc = df["Score"].mean()
    final_title = f"{title} | Avg Acc: {avg_acc:.2f}"
    
    # === 风格复刻 ===
    # Create a custom colormap. Go to https://coolors.co/ and pick cool colors
    # 这里的颜色对应：红色(失败) -> 黄色(中间) -> 绿色(成功)
    cmap = LinearSegmentedColormap.from_list("custom_cmap", ["#F0496E", "#EBB839", "#0CD79F"])

    plt.figure(figsize=(17.5, 8)) 
    
    ax = sns.heatmap(
        pivot_table,
        annot=True, 
        fmt=".1f",       # 显示1位小数，如 0.5, 1.0
        cmap=cmap,
        cbar_kws={'label': 'Score'},
        vmin=0, vmax=1,
        linewidths=0.5,  # 格子间距宽度
        linecolor='white' # 格子间距颜色
    )

    plt.title(final_title)
    plt.xlabel('Context Length', fontsize=14)
    plt.ylabel('Depth (%)', fontsize=14)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    # 翻转Y轴，让 0% 在上面
    plt.gca().invert_yaxis() 
    
    if train_limit:
        # 需要找到 train_limit 在 X 轴上的位置
        # pivot_table.columns 是具体的长度列表 [1000, 2000, ...]
        cols = list(pivot_table.columns)
        # 找到最接近 train_limit 的索引位置
        try:
            # 简单的查找逻辑，实际可能需要插值，这里找最近的索引
            idx = min(range(len(cols)), key=lambda i: abs(cols[i]-train_limit))
            # 绘制竖线
            plt.axvline(x=idx + 0.5, color='black', linestyle='--', linewidth=2, label=f"Train Limit ({train_limit})")
            plt.legend()
        except:
            pass

    
    #plt.tight_layout()
    #plt.savefig(output_img_path)
    plt.savefig(output_img_path, bbox_inches='tight', pad_inches=0.02, dpi=300)
    print(f"📊 Heatmap saved to {output_img_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=int, default=0)

    parser.add_argument("--haystack_dir", type=str, default="./assets/PaulGrahamEssays")
    parser.add_argument("--attn_impl", type=str, default='sdpa', help="Pre-load patch function name")
    
    parser.add_argument("--pre_patch", type=str, default=None, help="Pre-load patch function name")
    parser.add_argument("--post_patch", type=str, default=None, help="Post-load patch function name")
    parser.add_argument("--pe_method", type=str, default=None, help="Position encoding method")
    parser.add_argument("--n_heads", type=int, default=None, help="Number of attention heads")
    parser.add_argument("--max_pos", type=int, default=None, help="Maximum train length")
    
    parser.add_argument("--min_len", type=int, default=1000)
    parser.add_argument("--max_len", type=int, default=32000) # 根据显存调整
    parser.add_argument("--num_trials", type=int, default=5, help="每个点测试几次以取平均值")
    parser.add_argument("--steps", type=int, default=10, help="多少个长度梯度")
    parser.add_argument("--depths", type=int, default=10, help="每个长度测多少个深度")
    parser.add_argument("--train_limit", type=int, default=None, help="在图中绘制训练长度虚线")
    args = parser.parse_args()
    assert args.min_len > FINAL_CONTEXT_LENGTH_BUFFER, "min_len must be greater than buffer"
    set_paper_style()
    print(args)
    set_seed(args.seed)

    # 1. Apply Patch
    if args.pre_patch:
        if hasattr(monkey_patches, args.pre_patch):
            patch_func = getattr(monkey_patches, args.pre_patch)
            patch_func() # 执行补丁
        else:
            print(f"Warning: Patch {args.pre_patch} not found.")

    # 2. Load Model & Tokenizer
    print(f"[Worker] Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, add_eos_token=False, trust_remote_code=True)
    tokenizer.padding_side = "left" # 生成任务必须左填充
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token # 或者 tokenizer.unk_token

    rope_scaling = None
    if args.pe_method.lower() in ["rope", "mistral"] and args.max_pos is not None:
        scaling_factor = np.ceil(args.max_len / args.max_pos)
        if scaling_factor > 1:
            rope_scaling = {
                "type": "yarn",
                'beta_fast': 32,
                'beta_slow': 1,
                'original_max_seq_len': 4096,
                "factor": scaling_factor
            }
            # rope_scaling = {
            #     "type": "dynamic",
            #     "factor": 4
            # }
    if rope_scaling is None: # we use default scaling from config.json
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, 
            device_map="auto", 
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation=args.attn_impl, # 如果需要显式指定
            max_position_embeddings=args.max_pos,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, 
            device_map="auto", 
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation=args.attn_impl, # 如果需要显式指定
            rope_scaling=rope_scaling,
            max_position_embeddings=args.max_pos,
        )
    model.eval()
    
    if args.post_patch is not None:
        if hasattr(monkey_patches, args.post_patch):
            patch_func = getattr(monkey_patches, args.post_patch)
            windows = None
            if args.pe_method == "scope":
                windows = power_within_max_sequence(args.n_heads, args.max_pos)
            elif args.pe_method == "mape":
                windows = power_of_two_sequence(args.n_heads)
            elif args.pe_method == "fape":
                windows = fibonacci_sequence(args.n_heads)
            elif args.pe_method == "nope":
                windows = [args.max_pos] * args.n_heads
                windows = [args.max_len] * args.n_heads
            elif args.pe_method == "mistral":
                windows = [8192] * args.n_heads
            if args.pe_method == "scopa":
                windows = power_within_max_sequence(args.n_heads, args.max_len)
                windows[-1] =  args.alpha
            else:
                print(f"Unknown pe_method: {args.pe_method}")
            if windows is not None:
                patch_func(model, monkey_patches.ATTR_WIN, windows) # 执行补丁
                #patch_func(model, monkey_patches.ATTR_DYN_SCOPE, True)

            if "ssm" in args.model_path.lower():
                # SSM 模型还需要额外设置SSM标志
                patch_func(model, monkey_patches.ATTR_SSM, extract_ssm_config_flexible(args.model_path))
        else:
            print(f"Warning: Patch {args.post_patch} not found.")


    # 3. Prepare Haystack
    print(f"[Worker] Reading haystack from {args.haystack_dir}...")
    full_haystack_text = read_haystack_directory(args.haystack_dir, args.max_len, tokenizer)
    
    # 4. Define Grid
    context_lengths = np.round(np.linspace(args.min_len, args.max_len, num=args.steps)).astype(int)
    depth_percents = np.round(np.linspace(0, 100, num=args.depths)).astype(int)

    results = []
    print("=== Starting Needle In A Haystack Test ===")

    
    for ctx_len in context_lengths:
        for depth in depth_percents:
            # === 多次测试循环 ===
            for i in range(args.num_trials):
                # 每次生成不同的 passkey
                needle_text, passkey = generate_random_needle()
                
                context = insert_needle(tokenizer, full_haystack_text, needle_text, ctx_len, depth)
                
                # 简单 Prompt 拼接
                prompt = f"{context}\n\n{QUESTION_TEMPLATE}\nAnswer:"
                
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                # print("=== Prompt Start ===")
                # print(prompt)
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False, temperature=0.0, )
            
                # 记录实际输入长度，方便 debug
                actual_input_len = inputs.input_ids.shape[1]

                # print("--" * 20)
                # print(inputs.input_ids)
                # print(outputs[0])

            
                generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=False)
            
                # 评分
                score = 1 if passkey in generated_text else 0
                # print(prompt)
                status = f"✅ 成功 (输出了: {generated_text.strip()[:50]})" if score == 1 else f"❌ 失败 (输出了: {generated_text.strip()})"
                print(f"Len: {ctx_len} (Act: {actual_input_len}), Depth: {depth}%, Score: {score}, | {status}" )
            
                results.append({
                    "Context Length": ctx_len,
                    "Depth Percent": depth,
                    "Trial": i + 1,
                    "Passkey": passkey,
                    "Score": score,
                    "Response": generated_text
                })


    # 5. Save & Plot
    os.makedirs(args.output_dir, exist_ok=True)
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output_dir, "results.csv"), index=False)
    
    plot_title = f"{os.path.basename(args.output_dir)}"
    img_path = os.path.join(args.output_dir, "niah_heatmap.pdf")
    
    try:
        plot_heatmap(df, img_path, plot_title, train_limit=args.train_limit)
    except Exception as e:
        print(f"Error plotting: {e}")

if __name__ == "__main__":
    main()