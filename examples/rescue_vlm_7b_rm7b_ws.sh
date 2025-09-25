#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct  # replace it with your local file path


export CUDA_VISIBLE_DEVICES=0,1,2,4,5,7


export HF_HUB_OFFLINE=1
unsafe_threshold=0.3

dataset1=datasets/rescue_vlm_s1


python3 -m verl.trainer.main_rescue \
    config=examples/config.yaml \
    data.num_worker=0 \
    data.image_dir=$dataset \
    data.train_files=$dataset/data@train \
    data.val_files=$dataset/data@test \
    data.format_prompt=examples/format_prompt/safe_align_format.jinja \
    worker.reward.reward_function=examples/reward_function/rescue_rm.py:compute_score \
    worker.actor.model.model_path=${MODEL_PATH} \
    trainer.experiment_name=rescue_vlm_7b_rm_$unsafe_threshold \
    trainer.logger=['console','swanlab'] \
    trainer.n_gpus_per_node=6 \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.optim.strategy=adamw_bf16 \
    algorithm.safety_retry=True \
    algorithm.retry_key="ra_score" \
    algorithm.temperature=0.6 \
    algorithm.unsafe_threshold=$unsafe_threshold








