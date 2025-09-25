export CUDA_VISIBLE_DEVICES=4
export NCCL_CUMEM_ENABLE=1
export TRANSFORMERS_OFFLINE=1
# export http_proxy=http://127.0.0.1:10808
# export https_proxy=http://127.0.0.1:10808

#Qwen/Qwen2.5-VL-7B-Instruct, Qwen/Qwen2.5-VL-3B-Instruct, generative-rlhf-v/GRLHF-7B-Instruct, generative-rlhf-v/GRLHF-3B-Instruct
#Qwen/Qwen2-VL-7B-Instruct, Qwen/Qwen2-VL-2B-Instruct, generative-rlhf-v/GRLHF-7B-Instruct, generative-rlhf-v/GRLHF-3B-Instruct
MODEL_PATH="Qwen/Qwen2.5-VL-3B-Instruct"        # 可以是 Hugging Face 名称 或 本地路径
PORT=8090                               # REST API 服务端口
                      # 多卡部署如 "0,1,2,3"

python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size 1 \
    --port $PORT \
    --disable-log-requests \
    --trust-remote-code \
    --dtype bfloat16  # 或 float16 / auto