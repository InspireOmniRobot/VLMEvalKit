# mkdir -p /storage/dataset/VLM/{LMUData/images,datasets,huggingface/hub,val_results}
# mkdir -p /root/.cache/huggingface/hub
# ln -sfn /storage/dataset/VLM/datasets/DA-2K /root/.cache/huggingface/hub/DA-2K-extracted

# source .venv/bin/activate

export LMUData=/storage/dataset/VLM/LMUData
export HF_HOME=/storage/dataset/VLM/huggingface
export HUGGINGFACE_HUB_CACHE=/storage/dataset/VLM/huggingface/hub
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

# cd /storage/code/xxx/VLMEvalKit
# qwen3-vl-8b-thinking  qwen3-vl-30b-a3b-thinking  qwen3-vl-235b-a22b-instruct
#  Instruct 用 16384 + 0.7，Thinking 用 40960 + 1.0

# python run.py \
#   --api-mode \
#   --data CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench RoboSpatialHome RefSpatial ERQA \
#   --model qwen3-vl-235b-a22b-instruct \
#   --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --key "$DASHSCOPE_API_KEY" \
#   --custom-prompt qwen3 \
#   --api-nproc 1 \
#   --max-tokens 16384 \
#   --temperature 0.7 \
#   --work-dir /storage/dataset/VLM/val_results \
#   --judge qwen-plus \
#   --judge-key "$DASHSCOPE_API_KEY" \
#   --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --judge-api-nproc 1 \
#   --reuse \
#   --verbose


python run.py \
  --api-mode \
  --data CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench RoboSpatialHome RefSpatial ERQA \
  --model qwen3-vl-8b-thinking \
  --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --key "$DASHSCOPE_API_KEY" \
  --custom-prompt qwen3 \
  --api-nproc 1 \
  --max-tokens 32768 \
  --temperature 1 \
  --work-dir /storage/dataset/VLM/val_results \
  --judge qwen-plus \
  --judge-key "$DASHSCOPE_API_KEY" \
  --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --judge-api-nproc 1 \
  --reuse \
  --verbose


python run.py \
  --api-mode \
  --data CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench RoboSpatialHome RefSpatial ERQA \
  --model qwen3-vl-30b-a3b-thinking \
  --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --key "$DASHSCOPE_API_KEY" \
  --custom-prompt qwen3 \
  --api-nproc 1 \
  --max-tokens 32768 \
  --temperature 1 \
  --work-dir /storage/dataset/VLM/val_results \
  --judge qwen-plus \
  --judge-key "$DASHSCOPE_API_KEY" \
  --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --judge-api-nproc 1 \
  --reuse \
  --verbose