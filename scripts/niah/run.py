import subprocess
import os
import argparse
import sys
import yaml # pip install pyyaml

def run_niah(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    defaults = config.get("defaults", {})
    jobs = config.get("jobs", [])
    base_output_dir = defaults.get("base_output_dir", "niah_results")

    for i, job in enumerate(jobs):
        # 合并参数
        cfg = {**defaults, **job}
        
        output_dir = os.path.join(base_output_dir, cfg["output_subdir"])
        
        print(f"\n🚀 [Job {i+1}/{len(jobs)}] Running NIAH for {cfg['output_subdir']}...")
        
        cmd = [
            "python", "niah_worker.py",
            "--model_path", cfg["model_path"],
            "--output_dir", output_dir,
            "--min_len", str(cfg["min_len"]),
            "--max_len", str(cfg["max_len"]),
            "--steps", str(cfg["steps"]),
            "--depths", str(cfg["depths"])
        ]
        if "seed" in cfg and cfg["seed"]:
            cmd.extend(["--seed", str(cfg["seed"])])
        
        if "alpha" in cfg and cfg["alpha"]:
            cmd.extend(["--alpha", str(cfg["alpha"])])

        if "attn_impl" in cfg and cfg["attn_impl"]:
            cmd.extend(["--attn_impl", cfg["attn_impl"]])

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

        if "num_trials" in cfg and cfg["num_trials"] is not None:
            cmd.extend(["--num_trials", str(cfg["num_trials"])])
            
        try:
            subprocess.run(cmd, check=True)
            print(f"✅ Job finished. Check result at {output_dir}/niah_heatmap.png")
        except subprocess.CalledProcessError:
            print(f"❌ Job failed for {cfg['output_subdir']}")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file (.json or .yaml)")
    args = parser.parse_args()
    run_niah(args.config)