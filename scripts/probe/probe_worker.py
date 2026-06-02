import argparse
import os
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from datasets import load_dataset
import glob

from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence,
    power_of_k_sequence,
)
import torchtitan.inference.modeling as monkey_patches
from torchtitan.tools.utils import set_seed

# 定义流式数据处理函数
def get_dataset_generator(data_path, tokenizer, max_length, limit_batches, add_bos=True):
    """
    流式数据加载器：
    1. 支持文件夹内多 txt 读取 (1 txt = 1 doc)
    2. 保持文档独立，不拼接
    3. 长度不足 max_length 则丢弃
    """
    
    # -----------------------------------------------------------
    # 1. 定义一个内部生成器，统一产出原始文本 (raw text)
    # -----------------------------------------------------------
    def raw_text_iterator():
        # 情况 A: 文件夹路径
        if os.path.isdir(data_path):
            # 检查是否是 OpenWebText 这种特殊数据集 (保留原逻辑兼容性)
            if os.path.basename(data_path).lower() == "openwebtext":
                ds = load_dataset(data_path, split='train', streaming=True)
                for sample in ds:
                    yield sample['text']
            else:
                # 改进点 1：遍历文件夹下的所有 .txt 文件
                # 使用 os.walk 或 glob 都可以，这里用 glob 递归查找
                files = glob.glob(os.path.join(data_path, "**/*.txt"), recursive=True)
                files.sort() #以此保证确定性的顺序（可选）
                
                for file_path in files:
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            # 读取整个文件作为一个文档
                            text = f.read()
                            yield text
                    except Exception as e:
                        print(f"Skipping file {file_path}: {e}")
                        
        # 情况 B: json/jsonl 文件
        elif data_path.endswith((".json", ".jsonl")):
            ds = load_dataset("json", data_files=data_path, split="train", streaming=True)
            for sample in ds:
                yield sample['text']
        
        # 情况 C: 单个 txt 文件
        elif os.path.isfile(data_path) and data_path.endswith(".txt"):
            with open(data_path, 'r', encoding='utf-8') as f:
                yield f.read()
        else:
            print(f"Unsupported data path: {data_path}")

    # -----------------------------------------------------------
    # 2. 准备 Tokenizer 配置
    # -----------------------------------------------------------
    # 获取 BOS token ID
    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    if add_bos and bos_token_id is None:
        print("Warning: Model has no BOS token, skipping add_bos.")
        add_bos = False

    # 计算需要的实际 Token 数量
    # 如果要加 BOS，则文本内容只需要 max_length - 1
    target_seq_len = max_length - 1 if add_bos else max_length

    current_batch = 0

    # -----------------------------------------------------------
    # 3. 遍历文档并处理
    # -----------------------------------------------------------
    for text in raw_text_iterator():
        if current_batch >= limit_batches:
            break
            
        if not text or not text.strip():
            continue

        # Tokenize (不加 special tokens，手动控制)
        tokens = tokenizer(text, add_special_tokens=False).input_ids
        
        # 改进点 3：长度检查
        # 如果当前文档长度小于目标长度，直接忽略
        if len(tokens) < target_seq_len:
            continue
            
        # 改进点 2：不拼接，直接截取头部
        # 从文档开头截取到 target_seq_len
        chunk = tokens[:target_seq_len]
        
        # 构造 input_ids
        if add_bos:
            input_ids = [bos_token_id] + chunk
        else:
            input_ids = chunk
            
        # 构造 attention_mask (因为我们丢弃了短的，保留的一定是满长的，所以全1)
        attention_mask = [1] * len(input_ids)
        
        # 再次确认长度（双重保险）
        assert len(input_ids) == max_length, f"Error: Generated length {len(input_ids)} != {max_length}"

        # Yield 结果
        yield {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "attention_mask": torch.tensor([attention_mask], dtype=torch.long)
        }
        
        current_batch += 1
            
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True, help="Path to local folder or file")
    parser.add_argument("--output_path", type=str, required=True)
    
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--limit_batches", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    
    # 核心开关
    parser.add_argument("--save_attn", action="store_true")
    parser.add_argument("--save_hidden", action="store_true")
    parser.add_argument("--no_bos", action="store_true", help="Disable adding BOS token explicitly")
    
    parser.add_argument("--pre_patch", type=str, default=None, help="Pre-load patch function name")
    parser.add_argument("--post_patch", type=str, default=None, help="Post-load patch function name")
    parser.add_argument("--pe_method", type=str, default=None, help="Position encoding method")
    parser.add_argument("--n_heads", type=int, default=None, help="Number of attention heads")
    parser.add_argument("--max_pos", type=int, default=None, help="Maximum position embeddings")
    parser.add_argument("--attn_impl", type=str, default="eager")

    args = parser.parse_args()
    print(args)

    # Apply Patch
    if args.pre_patch:
        if hasattr(monkey_patches, args.pre_patch):
            patch_func = getattr(monkey_patches, args.pre_patch)
            patch_func() # 执行补丁
        else:
            print(f"Warning: Patch {args.pre_patch} not found.")

    # Eager check
    if args.save_attn and args.attn_impl != "eager":
        print("Force switching to 'eager' implementation for attention saving.")
        args.attn_impl = "eager"

    # Load Model & Tokenizer
    print(f"Loading {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=args.attn_impl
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

            # for analysis of different variants of ScoPE
            elif args.pe_method in ["ScoPE-a", "ScoPE-b", "ScoPE-c", "ScoPE-d", "ScoPE-e", "ScoPE-f", "ScoPE-g"]:
                coef = {
                    "ScoPE-a": 1.8,
                    "ScoPE-b": 1.9,
                    "ScoPE-c": 2.0,
                    "ScoPE-d": 2.1,
                    "ScoPE-e": 2.2,
                    "ScoPE-f": 2.5,
                    "ScoPE-g": 3.0,
                }
                windows = power_of_k_sequence(coef[args.pe_method], args.n_heads)
            elif args.pe_method in ["ScoPE-x"]:
                windows = [1, 113, 227, 341, 455, 568, 682, 796, 910, 1024]
            # end for analysis
            
            else:
                print(f"Unknown pe_method: {args.pe_method}")
            if windows is not None:
                patch_func(model, monkey_patches.ATTR_WIN, windows) # 执行补丁

            if "ssm" in args.model_path.lower():
                # SSM 模型还需要额外设置SSM标志
                patch_func(model, monkey_patches.ATTR_SSM, True)
        else:
            print(f"Warning: Patch {args.post_patch} not found.")


    # Generator
    # 默认开启 add_bos，除非指定 --no_bos
    use_bos = not args.no_bos
    data_gen = get_dataset_generator(
        args.data_path, 
        tokenizer, 
        args.max_length, 
        args.limit_batches, 
        add_bos=use_bos
    )
    
    os.makedirs(args.output_path, exist_ok=True)
    
    print(f"Starting probe (BOS={use_bos})...")
    
    with torch.no_grad():
        # 注意：这里不再是简单的 enumerate list，而是 generator
        for i, batch in tqdm(enumerate(data_gen), total=args.limit_batches):
            
            # 将数据移到 GPU
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask, # 显式传入 mask
                output_attentions=args.save_attn, 
                output_hidden_states=args.save_hidden,
                use_cache=False,
                return_dict=True
            )
            
            batch_dir = os.path.join(args.output_path, f"batch_{i}")
            os.makedirs(batch_dir, exist_ok=True)

            torch.save(input_ids.cpu(), os.path.join(batch_dir, "input_ids.pt"))
            
            # 1. Save Attention
            if args.save_attn and outputs.attentions:
                for layer_idx, attn_tensor in enumerate(outputs.attentions):
                    save_path = os.path.join(batch_dir, f"layer_{layer_idx}_attn.pt")
                    # [batch, head, seq, seq] -> float16 CPU
                    torch.save(attn_tensor.cpu().to(torch.float16), save_path)

            # 2. Save Hidden States
            if args.save_hidden and outputs.hidden_states:
                for layer_idx, hidden_tensor in enumerate(outputs.hidden_states):
                    save_path = os.path.join(batch_dir, f"layer_{layer_idx}_hidden.pt")
                    # [batch, seq, dim] -> bfloat16 CPU
                    torch.save(hidden_tensor.cpu().to(torch.bfloat16), save_path)

            del outputs
            torch.cuda.empty_cache()

    print("Probe finished.")

if __name__ == "__main__":
    set_seed(42)
    main()