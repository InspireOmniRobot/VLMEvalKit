from pathlib import Path
import os

from huggingface_hub import snapshot_download


models = [
    ("BAAI/RoboBrain2.0-7B", "/storage/dataset/VLM/MODEL/RoboBrain2-7B"),
    ("BAAI/RoboBrain2.0-3B", "/storage/dataset/VLM/MODEL/RoboBrain2-3B"),
]

# 优先用环境变量 HF_TOKEN；如果没有，就使用 hf auth login 保存的临时登录信息
token = os.environ.get("HF_TOKEN") or True

for repo_id, local_dir in models:
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n开始/继续下载: {repo_id}")
    print(f"保存目录: {local_dir}")

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=local_dir,
        token=token,
        max_workers=1,
    )

    print(f"完成: {repo_id}")
    
# nohup python download_robobrain2.py > download_robobrain2.log 2>&1 &
# tail -f download_robobrain2.log