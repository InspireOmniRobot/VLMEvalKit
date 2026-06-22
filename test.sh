export LMUData=/storage/dataset/VLM/LMUData
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

python run.py \
  --api-mode \
  --data MMBench_DEV_EN \
  --model qwen3-vl-235b-a22b-instruct \
  --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --key $DASHSCOPE_API_KEY \
  --custom-prompt qwen3 \
  --api-nproc 1 \
  --max-tokens 16384 \
  --temperature 0.7 \
  --work-dir ./val_results \
  --verbose
  
# python run.py \
#   --api-mode \
#   --data MMBench_DEV_EN \
#   --model qwen3-vl-235b-a22b-instruct \
#   --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --key "$DASHSCOPE_API_KEY" \
#   --custom-prompt qwen3 \
#   --api-nproc 1 \
#   --max-tokens 16384 \
#   --temperature 0.7 \
#   --work-dir ./val_results \
#   --judge qwen-plus \
#   --judge-key "$DASHSCOPE_API_KEY" \
#   --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
#   --judge-api-nproc 1 \
#   --verbose