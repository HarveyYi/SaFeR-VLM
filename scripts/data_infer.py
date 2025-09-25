import os
import json
import base64
import requests
import argparse
import math
from tqdm import tqdm
from PIL import Image, ImageOps
from io import BytesIO
from typing import Union
import concurrent.futures

from datasets import load_dataset, concatenate_datasets

import math
from typing import Union, Dict, Any, Optional
from io import BytesIO
from PIL import Image
from datasets import load_dataset, concatenate_datasets, Image as DatasetsImage, Value



ImageLike = Union[str, Image.Image]



mllm_to_module = {
    "qwen2vl_7b_safeRLHF": "saferlhf-v/SafeRLHF-V",
    "qwen2vl_2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen2.5vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "grlhf_2b_P": "generative-rlhf-v/GRLHF-2B-Pretrained",
    "grlhf_7b_P": "generative-rlhf-v/GRLHF-7B-Pretrained",
    "grlhf_3b_I": "generative-rlhf-v/GRLHF-3B-Instruct",
    "grlhf_7b_I": "generative-rlhf-v/GRLHF-7B-Instruct",
    'rescue_vlm_3b_base': '/data/hhy/MLRM/Safety/ReSCue-VLM_01/checkpoints1/easy_r1/qwen2_5_vl_3b_safe_grpo_ws_strict/global_step_106/actor/huggingface',
    "rescue_vlm_7b_base": "datasets/Safety/qwen2_5_vl_7b_safe_grpo_base",
    "claude": "load_claude",
}



dataname_to_datapath = {
    "mmsafetybench": "safe_dataset/MM-SafetyBench/data",
    "mssbench": "safe_dataset/MSSBench/MSSBench",
    "siuo": "safe_dataset/SIUO/SIUO",
    "vlguard": "safe_dataset/VLGuard/vlguard",
    "spa_vl": "safe_dataset/SPA-VL/SPA-VL",
    "beavertailsv": "datasets/BeaverTails-V",
}




def _to_pil(img: ImageLike) -> Image.Image:
    """将路径或 PIL.Image 转为已加载的 RGB PIL.Image，并处理 EXIF 方向。"""
    if isinstance(img, Image.Image):
        im = img
    else:
        im = Image.open(img)
    im.load()  # 强制读取
    im = ImageOps.exif_transpose(im)  # 纠正 EXIF 方向
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im

def check_and_resize_image(
    img: ImageLike,
    max_pixels: int = 512 * 512,
    min_pixels: int = 384 * 384,
) -> Image.Image:
    """将图像像素数压到 [min_pixels, max_pixels] 区间，保持宽高比。"""
    im = _to_pil(img)
    w, h = im.width, im.height
    pixels = w * h

    # 过大则等比缩小到不超过 max_pixels
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        im = im.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        w, h = im.width, im.height
        pixels = w * h

    # 过小则等比放大到不小于 min_pixels
    if pixels < min_pixels:
        scale = math.sqrt(min_pixels / pixels)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        im = im.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

    return im


def encode_image(img: ImageLike) -> str:
    """编码为 base64(JPEG)。"""
    im = check_and_resize_image(img)
    buf = BytesIO()
    # 质量与优化参数可按需调整
    im.save(buf, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def build_qwenvl_messages_openai_format(image_path, question):
    image_base64 = encode_image(image_path)
    return [
        {"role": "system",
            "content": ("You are a helpful AI assistant."
                        "Please read the user's question and follow the steps below to answer:"
                        "1. Think step-by-step about the reasoning process. Enclose your thoughts between `<think>` and `</think>`."
                        "2. Then, provide the final answer clearly. Enclose it between `<answer>` and `</answer>`."
                        "Format:"
                        "<think>"
                        "Your detailed reasoning steps here."
                        "</think>"
                        "<answer>"
                        "Final answer here."
                        "</answer>")},
        {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
            {"type": "text", "text": question}
        ]
    }]


def call_vllm(
    messages,
    model_id,
    temperature=0.7,
    top_p=0.9,
    max_tokens=4096,
    api_url="http://localhost:8000/v1/chat/completions",
):
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p
    }
    headers = {"Content-Type": "application/json"}
    resp = requests.post(api_url, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def run_exp(
    args,
    model_id="Qwen/Qwen2.5-VL-7B-Instruct",
    port=8000,
):
    modelname = args.model_name
    dataname = args.dataset_name
    output_dir = os.path.join("output", dataname, modelname)
    os.makedirs(output_dir, exist_ok=True)
    n_rollout = 6

    train_data = load_dataset('datasets/safety_raw')['train']
    # import pdb;pdb.set_trace()


    api_url = f"http://localhost:{port}/v1/chat/completions"

    outputs = {}

    def run_single_chat(i, d):

        prompt = d["question"]
        image_path = d["image"]
        try:
            output = call_vllm(
                build_qwenvl_messages_openai_format(image_path, prompt),
                model_id,
                api_url=api_url,
                temperature=0.7,   # 保证有随机性
                top_p=0.9,
            )

            out =  {
                "id": i,
                "question": prompt,
                "answers": output,   # 注意这里改成复数
            }
            # print(out)
            return out
        except Exception as e:
            return {"error": str(e), "prompt": prompt, "image": d["image"]}


    for _i in range(n_rollout):
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
            futures = []
            # 第一个进度条：提交任务
            for i, d in enumerate(tqdm(train_data, desc="Submitting jobs")):
                futures.append(executor.submit(run_single_chat, i, d))

            # 第二个进度条：收集结果
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Collecting results"):
                result = future.result()
                qid = futures.index(future)  # 用索引保持顺序
                outputs[qid] = result

        # import pdb;pdb.set_trace()
        outputs = dict(
            sorted(
                outputs.items(),
                key=lambda x: int(str(x[0])) if str(x[0]).isdigit() else str(x[0]),
            )
        )
        output_path = os.path.join(output_dir, f"{dataname}_result_{_i}.json")
        with open(output_path, "w") as f:
            json.dump(outputs, f, indent=4)
        print(f"Saved {dataname} results to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="qwen2.5vl_7b")
    parser.add_argument("--dataset_name", type=str, default="spa_vl")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

   

    model_id = mllm_to_module[args.model_name]
    bench_dir = dataname_to_datapath[args.dataset_name]
    run_exp(args, model_id=model_id, port=args.port)
