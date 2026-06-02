# run_ppl.py
import subprocess
import os
import argparse
import json
import sys

try:
    import yaml
except ImportError:
    yaml = None

def load_configs(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    _, ext = os.path.splitext(config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        if ext.lower() in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        else:
            return json.load(f)

def run_evaluation(config_file):
    data = load_configs(config_file)
    defaults = data.get("defaults", {})
    jobs = data.get("jobs", [])

    base_output_dir = defaults.get("base_output_dir", "ppl_results")
    data_cache_dir = defaults.get("data_cache_dir", "./proof-pile-10k") # select_text.py 的输出目录

    for i, job in enumerate(jobs):
        cfg = {**defaults, **job}
        
        if "model_path" not in cfg or "output_name" not in cfg:
            continue

        output_path = os.path.join(base_output_dir, cfg["output_name"], "ppl_curve.json")
        
        cmd = [
            "python", "ppl_worker.py",
            "--model_path", cfg["model_path"],
            "--data_dir", data_cache_dir,
            "--output_path", output_path,
            "--device", str(cfg.get("device", "cuda:0"))
        ]

        # 可选参数
        if "checkpoints" in cfg:
            # 允许 list 转 string: [1024, 2048] -> "1024,2048"
            if isinstance(cfg["checkpoints"], list):
                val = ",".join(map(str, cfg["checkpoints"]))
            else:
                val = str(cfg["checkpoints"])
            cmd.extend(["--checkpoints", val])
            
        if "stride" in cfg: cmd.extend(["--stride", str(cfg["stride"])])
        if "num_docs" in cfg: cmd.extend(["--num_docs", str(cfg["num_docs"])])
        if "chunk_size" in cfg: cmd.extend(["--chunk_size", str(cfg["chunk_size"])])
        
        if "attn_impl" in cfg:
            cmd.extend(["--attn_impl", str(cfg["attn_impl"])])
            
        if "pre_patch" in cfg and cfg["pre_patch"]:
            cmd.extend(["--pre_patch", cfg["pre_patch"]])
        
        if "post_patch" in cfg and cfg["post_patch"] is not None:
            cmd.extend(["--post_patch", str(cfg["post_patch"])])
            
        if "pe_method" in cfg and cfg["pe_method"] is not None:
            cmd.extend(["--pe_method", str(cfg["pe_method"])])

        if "n_heads" in cfg and cfg["n_heads"] is not None:
            cmd.extend(["--n_heads", str(cfg["n_heads"])])
        
        if "max_pos" in cfg and cfg["max_pos"] is not None:
            cmd.extend(["--max_pos", str(cfg["max_pos"])])

        print(f"\n🚀 Launching PPL Job [{i+1}/{len(jobs)}]: {cfg['output_name']}...")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            print(f"❌ Job failed: {cfg['output_name']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    print(args)
    run_evaluation(args.config)