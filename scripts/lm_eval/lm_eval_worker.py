# eval_worker.py
import argparse
import json
import os
import torch
import numpy as np
# 引入 lm_eval 核心组件
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# 引入你的补丁
from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence,
    power_of_k_sequence,
    uniform_within_max_sequence,
)
import torchtitan.inference.modeling as monkey_patches

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="hellaswag")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--attn_impl", type=str, default='sdpa', help="Pre-load patch function name")
    parser.add_argument("--max_batch_size", type=int, default=8, help="max batch size")
    parser.add_argument("--num_fewshot", type=int, default=2, help="num of few shot")

    parser.add_argument("--pre_patch", type=str, default=None, help="Pre-load patch function name")
    parser.add_argument("--post_patch", type=str, default=None, help="Post-load patch function name")
    parser.add_argument("--pe_method", type=str, default=None, help="Position encoding method")
    parser.add_argument("--n_heads", type=int, default=None, help="Number of attention heads")
    parser.add_argument("--max_pos", type=int, default=None, help="Maximum position embeddings")
    parser.add_argument("--max_len", type=int, default=None, help="Maximum position embeddings to process")
    args = parser.parse_args()

    print(f"=== Starting Worker for {args.model_path} ===")

    # -------------------------------------------------------
    # 1. 在模型加载前：执行 Monkey Patch (Pre-load)
    # -------------------------------------------------------
    if args.pre_patch:
        if hasattr(monkey_patches, args.pre_patch):
            patch_func = getattr(monkey_patches, args.pre_patch)
            patch_func() # 执行补丁
        else:
            print(f"Warning: Patch {args.pre_patch} not found.")

    # -------------------------------------------------------
    # 2. 加载模型 (使用 lm_eval 的 HFLM 包装器)
    # -------------------------------------------------------
    # HFLM 会自动处理 device_map="auto" 等逻辑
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
                'original_max_seq_len': args.max_pos,
                "factor": scaling_factor
            }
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
    

    # -------------------------------------------------------
    # 3. 在模型加载后：修改模型实例 (Post-load)
    # -------------------------------------------------------
    # lm_obj.model 是实际的 HuggingFace 模型实例 (torch.nn.Module)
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
                windows = [args.max_len] * args.n_heads
            elif args.pe_method == "mistral":
                windows = [8192] * args.n_heads
            elif args.pe_method in ["scope-a", "scope-b", "scope-c", "scope-d", "scope-e", "scope-f", "scope-g"]:
                coef = {
                    "scope-a": 1.8,
                    "scope-b": 1.9,
                    "scope-c": 2.0,
                    "scope-d": 2.1,
                    "scope-e": 2.2,
                    "scope-f": 2.5,
                    "scope-g": 3.0,
                }
                windows = power_of_k_sequence(coef[args.pe_method], args.n_heads)
            elif args.pe_method in ["scope-1.2", "scope-1.3", "scope-1.4", "scope-1.5"]:
                coef = {
                    "scope-1.2": 1.2,
                    "scope-1.3": 1.3,
                    "scope-1.4": 1.4,
                    "scope-1.5": 1.5,
                }
                windows = power_of_k_sequence(coef[args.pe_method], args.n_heads)
            elif args.pe_method in ["scope-u"]:
                windows = torch.tensor(uniform_within_max_sequence(args.n_heads, args.max_pos), dtype=torch.float32)
            else:
                print(f"Unknown pe_method: {args.pe_method}")
            if windows is not None:
                patch_func(model, monkey_patches.ATTR_WIN, windows) # 执行补丁
                if 'scope' ==  args.pe_method:
                    patch_func(model, monkey_patches.ATTR_DYN_SCOPE, True)

        else:
            print(f"Warning: Patch {args.post_patch} not found.")

    lm_obj = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size="auto",  # 或者指定具体数字
        max_batch_size=args.max_batch_size,   # 限制最大 batch 防止 OOM
        trust_remote_code=True,
        add_bos_token=True,
        attn_implementation=args.attn_impl, 
        max_length=args.max_len if args.max_len else 4096, 
        confirm_run_unsafe_code=True,
    )

    # -------------------------------------------------------
    # 4. 运行评估
    # -------------------------------------------------------
    results = simple_evaluate(
        model=lm_obj,
        tasks=args.tasks.split(","),
        num_fewshot=args.num_fewshot,
        log_samples=True,
        confirm_run_unsafe_code=True,
    )
    out = make_table(results)
    print(out)

    # -------------------------------------------------------
    # 5. 保存结果
    # -------------------------------------------------------
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2, default=lambda o: str(o))
    
    with open(os.path.join(os.path.dirname(args.output_path), "overall.txt"), "w") as f:
        f.write(out)
    
    print(f"=== Finished. Results saved to {args.output_path} ===")

if __name__ == "__main__":
    main()