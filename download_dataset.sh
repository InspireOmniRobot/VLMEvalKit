export HF_HOME=/storage/dataset/VLM/huggingface
export LMUData=/storage/dataset/VLM/LMUData
export HF_ENDPOINT=https://hf-mirror.com
# RefSpatial-Expand
huggingface-cli download JingkunAn/RefSpatial-Expand-Bench --repo-type dataset \
  --local-dir /storage/dataset/VLM/RefSpatial-Expand-Bench --max-workers 1

# Where2Place
huggingface-cli download wentao-yuan/where2place --repo-type dataset \
  --local-dir /storage/dataset/VLM/where2place --max-workers 1

# EgoPlan-Bench2
huggingface-cli download qiulu66/EgoPlan-Bench2 --repo-type dataset \
  --local-dir /storage/dataset/VLM/EgoPlan-Bench2 --max-workers 1

# RoboBench
huggingface-cli download LeoFan01/RoboBench --repo-type dataset \
  --local-dir /storage/dataset/VLM/RoboBench --max-workers 1

# hfd LeoFan01/RoboBench --dataset --local-dir /storage/dataset/VLM/RoboBench -x 2 -j 1

# ShareRobot（affordance + trajectory + images）
huggingface-cli download BAAI/ShareRobot --repo-type dataset \
  --local-dir /storage/dataset/VLM/ShareRobot --max-workers 1


# export HF_ENDPOINT=https://hf-mirror.com && huggingface-cli download TianxingChen/RoboTwin2.0 --repo-type dataset --include "dataset/*/aloha-agilex_randomized_500.zip" --local-dir /storage/dataset/RoboTwin2/ --local-dir-use-symlinks False --max-workers 1

hfd TianxingChen/RoboTwin2.0 --dataset \
  --include 'dataset/*/aloha-agilex_randomized_500.zip' \
  --local-dir /storage/dataset/VLM/RoboTwin2 \
  -x 4 -j 2