mkdir -p /storage/dataset/VLM/MODEL

# 2B
huggingface-cli download Alibaba-DAMO-Academy/RynnBrain-2B \
  --local-dir /storage/dataset/VLM/MODEL/RynnBrain-2B

# 8B
huggingface-cli download Alibaba-DAMO-Academy/RynnBrain-8B \
  --local-dir /storage/dataset/VLM/MODEL/RynnBrain-8B