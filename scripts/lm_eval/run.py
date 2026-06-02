import subprocess
import os
import argparse
import json
import sys
import yaml

def load_configs(config_path):
    """根据文件扩展名加载 JSON 或 YAML 配置"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    _, ext = os.path.splitext(config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if ext.lower() in ['.yaml', '.yml']:
            if yaml is None:
                raise ImportError("Detected .yaml file but PyYAML is not installed. Run `pip install pyyaml`.")
            return yaml.safe_load(f)
        elif ext.lower() == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported file extension: {ext}. Use .json or .yaml")

def run_evaluation(config_file):
    # 1. 加载配置
    try:
        data = load_configs(config_file)
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)

    # 支持两种格式：
    # 1. 直接是一个列表 [ {...}, {...} ]
    # 2. 是一个字典，包含 defaults 和 jobs { "defaults": {...}, "jobs": [...] }
    
    defaults = {}
    jobs = []

    if isinstance(data, list):
        jobs = data
    elif isinstance(data, dict):
        defaults = data.get("defaults", {})
        jobs = data.get("jobs", [])
    else:
        print("Invalid config format. Must be a list of jobs or a dict with 'jobs' key.")
        sys.exit(1)

    base_output_dir = defaults.get("base_output_dir", "results")

    # 2. 遍历任务
    for i, job in enumerate(jobs):
        # 将 defaults 和当前 job 配置合并 (job 覆盖 defaults)
        cfg = {**defaults, **job}
        
        # 必填项检查
        if "model_path" not in cfg or "output_subdir" not in cfg:
            print(f"⚠️ Skipping job #{i}: Missing 'model_path' or 'output_subdir'")
            continue

        # 构建输出路径
        output_path = os.path.join(base_output_dir, cfg["output_subdir"], "detail.json")
        
        # 构建命令 
        cmd = [
            "python", "lm_eval_worker.py",
            "--model_path", cfg["model_path"],
            "--output_path", output_path
        ]

        # 处理可选参数
        # tasks: 如果没指定，eval_worker.py 会用它自己的默认值，这里我们显式传递
        if "num_fewshot" in cfg:
            cmd.extend(["--num_fewshot", str(cfg["num_fewshot"])])
        
        if "max_batch_size" in cfg and cfg["max_batch_size"]:
            cmd.extend(["--max_batch_size", str(cfg["max_batch_size"])])

        if "attn_impl" in cfg and cfg["attn_impl"]:
            cmd.extend(["--attn_impl", cfg["attn_impl"]])

        if "tasks" in cfg:
            cmd.extend(["--tasks", cfg["tasks"]])
        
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
        
        if "max_len" in cfg and cfg["max_len"] is not None:
            cmd.extend(["--max_len", str(cfg["max_len"])])
        # 如果你有其他参数（比如 batch_size, device 等），也可以在这里继续扩展
        # 例如: if "device" in cfg: cmd.extend(["--device", cfg["device"]])

        print(f"\n🚀 Launching job [{i+1}/{len(jobs)}]: {cfg['output_subdir']}...")
        print(f"Command: {' '.join(cmd)}")

        try:
            # 启动子进程
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            print(f"❌ Job failed: {cfg['output_subdir']}")
            # 可以选择 continue 继续跑下一个，或者 sys.exit(1) 停止
        except Exception as e:
            print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LM Evaluation Orchestrator")
    parser.add_argument("--config", type=str, required=True, help="Path to config file (.json or .yaml)")
    args = parser.parse_args()

    run_evaluation(args.config)