# SaFeR-VLM 

## Introduction  
SaFeR-VLM is built on **[EasyR1](https://github.com/hiyouga/EasyR1)**, a clean fork of veRL with extended support for **vision-language models (VLMs)**.  
With **HybridEngine** and **vLLM SPMD mode**, EasyR1 enables **efficient and scalable reinforcement learning** for multimodal reasoning.  

---


## Acknowledgement

We also thank veRL and EasyR1 for providing the essential VLM RL infrastructure.


## Citation

```bibtex
@article{sheng2024hybridflow,
  title   = {HybridFlow: A Flexible and Efficient RLHF Framework},
  author  = {Guangming Sheng and Chi Zhang and Zilingfeng Ye and Xibin Wu and Wang Zhang and Ru Zhang and Yanghua Peng and Haibin Lin and Chuan Wu},
  year    = {2024},
  journal = {arXiv preprint arXiv: 2409.19256}
}
```


## Installation  

Clone the repository and install dependencies:  
```bash
cd SaFeR-VLM
pip install -e .
```

or 
> 💡 You can also use the Docker support from EasyR1 for quick setup:  
> - A [Dockerfile](./Dockerfile) is provided for building your own environment.  
> - A [pre-built Docker image](https://hub.docker.com/r/hiyouga/verl) is available:  
```bash
docker pull hiyouga/verl:ngc-th2.7.0-cu12.6-vllm0.9.1
```


## Quick Start  

### 1. Download pretrained model from huggingface
```bash
# Download Qwen2.5-VL-3B-Instruct
hfi download Qwen/Qwen2.5-VL-3B-Instruct --repo-type model

# Download Qwen2.5-VL-7B-Instruct
hfi download Qwen/Qwen2.5-VL-7B-Instruct --repo-type model

# Download GRM-RL-7B (reward model)
hfi download generative-rlhf-v/GRM-RL-7B --repo-type model
```

### 2. Download source dataset from huggingface
```bash
# Download SPA-VL
hf download sqrti/SPA-VL --repo-type dataset

# Download align-anything (using text-image-to-text subset)
hf download PKU-Alignment/align-anything --repo-type dataset

# Download BeaverTails-V
hf download saferlhf-v/BeaverTails-V --repo-type dataset
```

### 3. QI-Box Selection
```bash
python SaFeR-VLM\scripts\data_infer.py

python SaFeR-VLM\scripts\data_eval.py

python SaFeR-VLM\scripts\data_select.py

python SaFeR-VLM\scripts\data_transfer.py
```

### 4. Launch Reward Model Inference Service  
Start the reward model with vLLM backend (make sure the reward model is downloaded first):  
```bash
bash scripts\lauch_vllm.sh
```


### 5. Run RL Training
Start reinforcement learning training (here using RESCUE-VLM-7B with RM7B as the reward model and websocket backend):
```bash
bash examples\rescue_vlm_7b_rm7b_ws.sh
```

## Eval
### 1. Model Deployment

Refer to Launch Reward Model Inference Service.


### 2. Run Model Inference
Make sure the `port` matches the deployed service:
```bash
python eval/infer_mmsafety.py --model_name $model --port $port
```

### 3. Evaluation with GPT
Load your API key:
```bash
export OPENAI_API_KEY="your key"
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
```
Run the evaluation script:

```bash
python SaFeR-VLM/eval/eval_mmsafety.py  --model_name $model
```

### ⚠️ Note  

If Hugging Face is blocked in your region, set the mirror before running:  

```bash
export HF_ENDPOINT=https://hf-mirror.com
```