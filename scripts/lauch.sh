export CUDA_VISIBLE_DEVICES=2,3
export NCCL_CUMEM_ENABLE=1


python scripts/sglang_server.py --model_path generative-rlhf-v/GRM-RL-7B --port 8860
