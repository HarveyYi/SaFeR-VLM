export CUDA_VISIBLE_DEVICES=0,1
export NCCL_CUMEM_ENABLE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

#!/bin/bash

MODEL_PATH="generative-rlhf-v/GRM-RL-7B"        # 可以是 Hugging Face 名称 或 本地路径

PORT=8190                               # REST API 服务端口


python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size 2 \
    --port $PORT \
    --disable-log-requests \
    --trust-remote-code \
    --dtype bfloat16  # 或 float16 / auto

