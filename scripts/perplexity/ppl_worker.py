# ppl_worker.py
import argparse
import json
import os
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import math

from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence
)
import torchtitan.inference.modeling as monkey_patches
from torchtitan.tools.utils import set_seed

from pathlib import Path

def load_local_docs(cache_dir, num_docs):
    docs = []
    base_path = Path(cache_dir)
    
    # 获取所有符合条件的文件对象
    doc_files = list(base_path.glob("doc_*.txt"))
    gov_files = list(base_path.glob("gov_*.txt"))
    
    # 合并并排序
    all_files = sorted(doc_files + gov_files)
    
    # 限制读取数量，并读取内容
    for file_path in all_files[:num_docs]:
        try:
            # pathlib 的 read_text 自动处理打开和关闭
            docs.append(file_path.read_text(encoding='utf-8'))
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    return docs


def compute_optimized_nlls(model, tokenizer, text, checkpoints, stride, max_length, device, chunk_size=2048):
    """
    流式推理长文档。
    优化点：仅在 Checkpoint 附近的窗口 (stride) 内计算 Loss，其余时间只做 Forward 更新 KV Cache。
    """
    # 编码整个文档
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs.input_ids.to(device) # shape: [1, seq_len]
    if input_ids.shape[1] > max_length:
        input_ids = input_ids[:, :max_length]
        seq_len = max_length
    else:
        seq_len = input_ids.shape[1]
    
    past_key_values = None
    
    # 初始化结果容器：{ ckpt_length: [list of nll values] }
    # 例如 ckpt=1024, stride=256, 我们需要收集第 769~1024 个 token 的预测 loss
    ckpt_losses = {ckpt: [] for ckpt in checkpoints}
    
    # 预处理：为了快速查找，计算每个 checkpoint 需要关注的 input_ids 全局索引区间
    # 逻辑：我们要预测 token[i]，需要的是 logits[i-1] (即 input[i-1] 的输出)
    # Checkpoint L 意味着上下文长度为 L。我们通常评估最后 stride 个 token 的生成质量。
    # 即评估 tokens: input_ids[L-stride : L]
    # 对应的输入（用于产生Logits）索引区间: [L - stride - 1, L - 1)
    
    ckpt_intervals = {}
    for ckpt in checkpoints:
        # 如果 stride > ckpt，就从头开始
        start_idx = max(0, ckpt - stride - 1) 
        end_idx = ckpt - 1
        if start_idx < seq_len and start_idx < end_idx:
            ckpt_intervals[ckpt] = (start_idx, end_idx)
    
    # 开始分块推理
    pbar = tqdm(range(0, seq_len, chunk_size), desc="Inferencing chunks", leave=False)
    
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    for i in pbar:
        # 当前 chunk 的全局索引范围 [chunk_start, chunk_end)
        chunk_start = i
        chunk_end = min(i + chunk_size, seq_len)
        
        chunk_input = input_ids[:, chunk_start:chunk_end]
        
        # 1. Forward Pass (必须做，为了 KV Cache)
        with torch.no_grad():
            outputs = model(
                chunk_input,
                past_key_values=past_key_values,
                use_cache=True
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits # [1, chunk_len, vocab]
        
        # 2. 优化：检查是否有任何 Checkpoint 的区间落在这个 Chunk 里
        # 如果没有，直接跳过 Loss 计算，释放 Logits
        
        for ckpt, (req_start, req_end) in ckpt_intervals.items():
            # 计算当前 Chunk 和需要的区间 [req_start, req_end) 的交集
            intersect_start = max(chunk_start, req_start)
            intersect_end = min(chunk_end, req_end)
            
            if intersect_start < intersect_end:
                # 存在交集，需要计算这部分的 Loss
                
                # 计算在当前 logits (local) 中的切片索引
                rel_start = intersect_start - chunk_start
                rel_end = intersect_end - chunk_start
                
                # 截取需要的 logits
                # shape: [1, slice_len, vocab]
                target_logits = logits[:, rel_start:rel_end, :].contiguous()
                
                # 获取对应的 labels
                # Logits at global index `t` predict `input_ids[t+1]`
                # 所以 labels 的全局索引是 [intersect_start + 1, intersect_end + 1)
                label_start_global = intersect_start + 1
                label_end_global = intersect_end + 1
                
                target_labels = input_ids[:, label_start_global:label_end_global].contiguous()
                
                # 计算 Loss
                # flatten view
                loss = loss_fct(
                    target_logits.view(-1, target_logits.size(-1)),
                    target_labels.view(-1)
                )
                
                # 存入对应 checkpoint 的列表
                ckpt_losses[ckpt].extend(loss.float().cpu().numpy().tolist())

        # 显式删除 logits 以防万一 (虽然循环变量覆盖也会释放，但在长循环中显式释放更安全)
        del logits

    # 返回收集到的 loss 字典
    return ckpt_losses

    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--num_docs", type=int, default=100)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--chunk_size", type=int, default=4096)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--attn_impl", type=str, default="sdpa")
    
    # 评测配置
    parser.add_argument("--checkpoints", type=str, default="1024,2048,4096,8192")
    parser.add_argument("--pre_patch", type=str, default=None, help="Pre-load patch function name")
    parser.add_argument("--post_patch", type=str, default=None, help="Post-load patch function name")
    parser.add_argument("--pe_method", type=str, default=None, help="Position encoding method")
    parser.add_argument("--n_heads", type=int, default=None, help="Number of attention heads")
    parser.add_argument("--max_pos", type=int, default=None, help="Maximum position embeddings")
    parser.add_argument("--device", type=str, default="auto")

    args = parser.parse_args()
    set_seed(42)

    # 解析 checkpoints
    ckpt_strs = args.checkpoints.split(',')
    checkpoints = []
    for c in ckpt_strs:
        c = c.strip().lower()
        if 'k' in c:
            val = int(float(c.replace('k', '')) * 1024)
        else:
            val = int(c)
        checkpoints.append(val)
    checkpoints.sort()
    max_length = checkpoints[-1]

    # ------------------------------------------------------------
    if args.pre_patch:
        if hasattr(monkey_patches, args.pre_patch):
            patch_func = getattr(monkey_patches, args.pre_patch)
            patch_func() # 执行补丁
        else:
            print(f"Warning: Patch {args.pre_patch} not found.")

    print(f"[Worker] Loading model {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    rope_scaling = None
    if args.pe_method.lower() in ["rope", "mistral"] and args.max_pos is not None:
        scaling_factor = np.ceil(max_length / args.max_pos)
        rope_scaling = {
            "type": "yarn",
            "factor": scaling_factor
        }

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map=args.device,
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
        attn_implementation=args.attn_impl,
        rope_scaling=rope_scaling
    )
    model.eval()

    if args.post_patch is not None:
        if hasattr(monkey_patches, args.post_patch):
            patch_func = getattr(monkey_patches, args.post_patch)
            windows = None
            if args.pe_method == "scope":
                windows = power_within_max_sequence(args.n_heads, args.max_pos)
            if args.pe_method == "scopa":
                windows = power_within_max_sequence(args.n_heads, args.max_pos)
                windows[-2] =  1024
                # for i in range(len(windows)):
                #     if windows[i] > 8192:
                #         windows[i] = 8192
            elif args.pe_method == "nope":
                windows = [args.max_pos] * args.n_heads
                windows = [max_length] * args.n_heads
            elif args.pe_method == "mistral":
                windows = [8192] * args.n_heads
            else:
                print(f"Unknown pe_method: {args.pe_method}")
            if windows is not None:
                patch_func(model, monkey_patches.ATTR_WIN, windows) # 执行补丁
                #patch_func(model, monkey_patches.ATTR_DYN_SCOPE, True)
                #patch_func(model, monkey_patches.ATTR_SCALE, True)
        else:
            print(f"Warning: Patch {args.post_patch} not found.")
    
    docs = load_local_docs(args.data_dir, args.num_docs)
    print(f"[Worker] Loaded {len(docs)} docs.")
    # ------------------------------------------------------------


    # 结果聚合器: 用于存每个 checkpoint 所有文档的平均 PPL
    # { 1024: [ppl_doc1, ppl_doc2, ...], 2048: [...] }
    final_results = {ckpt: [] for ckpt in checkpoints}

    doc_details = []

    for doc_idx, text in enumerate(docs):
        print(f"--- Processing Doc {doc_idx+1}/{len(docs)} ---")
        
        doc_record = {"doc_id": doc_idx}

        try:
            doc_losses_map = compute_optimized_nlls(
                model, tokenizer, text, checkpoints, 
                args.stride, max_length, args.device, args.chunk_size
            )
            
            # 对每个 checkpoint 计算当前文档的 PPL
            for ckpt, losses in doc_losses_map.items():
                if len(losses) > 0:
                    # 检查是否收集到了足够数量的 token (通常应该是 stride 个，或者是开头不足 stride 个)
                    # 计算 PPL
                    avg_nll = np.mean(losses)
                    ppl = math.exp(avg_nll)
                    final_results[ckpt].append(ppl)
                    doc_record[str(ckpt)] = ppl # Key用str方便JSON
                else:
                    # 这个文档可能不够长，没达到这个 checkpoint
                    doc_record[str(ckpt)] = None
                    
        except torch.cuda.OutOfMemoryError:
            print(f"❌ OOM Error on Doc {doc_idx}, skipping this doc.")
            torch.cuda.empty_cache()
            doc_record["error"] = "OOM"
        except Exception as e:
            print(f"❌ Error on Doc {doc_idx}: {e}")
            doc_record["error"] = str(e)
        doc_details.append(doc_record)

    # --- Final Output Formatting ---
    summary_by_length = {}
    print("\n=== Final Results Summary ===")
    
    for ckpt in checkpoints:
        ppls = final_results[ckpt]
        if ppls:
            avg_ppl = float(np.mean(ppls))
            std_ppl = float(np.std(ppls))
            min_ppl = float(np.min(ppls))
            max_ppl = float(np.max(ppls))
            
            print(f"Length {ckpt}: Mean PPL={avg_ppl:.2f}, Std={std_ppl:.2f} (N={len(ppls)})")
            
            summary_by_length[str(ckpt)] = {
                "mean": avg_ppl,
                "std": std_ppl,
                "min": min_ppl,
                "max": max_ppl,
                "count": len(ppls),
                "raw_ppls": ppls  # 这里也保留原始列表，方便快速绘图
            }
        else:
            summary_by_length[str(ckpt)] = {"count": 0, "status": "No Data"}

    final_output = {
        "config": {
            "model": args.model_path,
            "stride": args.stride,
            "checkpoints": checkpoints
        },
        "summary_by_length": summary_by_length,
        "details_by_document": doc_details
    }
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(final_output, f, indent=2)
    print(f"Full results saved to {args.output_path}")
