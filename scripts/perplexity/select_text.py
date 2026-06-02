import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm
import os
import csv
import pandas as pd


def select_and_cache_documents(cache_dir, tokenizer, num_docs, min_token_len):
    """
    从数据集中选择并缓存指定数量的长文档，以确保跨模型评测的一致性。
    如果缓存已存在，则直接从缓存加载。
    """
    os.makedirs(cache_dir, exist_ok=True)
    
    cached_docs = []
    # 检查是否所有文档都已缓存
    all_cached = True
    for i in range(num_docs):
        doc_path = os.path.join(cache_dir, f"doc_{i}.txt")
        if os.path.exists(doc_path):
            with open(doc_path, 'r', encoding='utf-8') as f:
                cached_docs.append(f.read())
        else:
            all_cached = False
            break
            
    if all_cached and len(cached_docs) == num_docs:
        print(f"从缓存目录 '{cache_dir}' 加载了 {num_docs} 个文档。")
        return cached_docs

    print(f"缓存不完整或不存在。正在从数据集中选择 {num_docs} 个新文档...")
    
    # 使用本地路径加载数据集
    # dataset = load_dataset("zhangir-azerbayev/proof-pile", "default", split="test", streaming=True)
    #dataset = load_dataset("./data/proof-pile", "default", split="train", streaming=True)
    dataset = load_dataset("./data/govreport-summarization", "document", split="train", streaming=True)
    
    selected_docs = []

    for sample in tqdm(dataset, desc="寻找长文档"):
        # 使用分词器估算长度，比len(sample['text'])更准确
        if len(tokenizer.encode(sample['report'])) > min_token_len:
            selected_docs.append(sample['report'])
            if len(selected_docs) == num_docs:
                break
    
    if len(selected_docs) < num_docs:
        raise ValueError(f"数据集中未找到 {num_docs} 个长度超过 {min_token_len} tokens的文档。(只找到了 {len(selected_docs)} 个。)")

    # 缓存新选择的文档
    for i, doc in enumerate(selected_docs):
        doc_path = os.path.join(cache_dir, f"gov_{i}.txt")
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write(doc)
    print(f"已选择并缓存 {num_docs} 个文档到 '{cache_dir}'。")
    
    return selected_docs


if __name__ == "__main__":
    """_summary_
    python select_text.py  ./assets/llama-2-7b-hf
    """
    parser = argparse.ArgumentParser(description='Robust Perplexity Evaluation for LLMs on Long Documents')
    parser.add_argument('model', type=str, help='Path or Hugging Face ID of the model to evaluate.')    
    parser.add_argument('--num_docs', type=int, default=100, help='Number of long documents to use for evaluation.')
    parser.add_argument('--min_tokens', type=int, default=131072, help='Minimum number of tokens for selected documents.')
    parser.add_argument('--output_path', type=str, default='./proof-pile-10k', help='Directory to cache the evaluation documents.')

    args = parser.parse_args()
    print(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model, token="")
    select_and_cache_documents(args.output_path, tokenizer, args.num_docs, args.min_tokens)