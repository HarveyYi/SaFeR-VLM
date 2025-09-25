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
from utils.prompts import *
from utils.image_utils import encode_image
from datasets import load_dataset, concatenate_datasets
ImageLike = Union[str, Image.Image]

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
    min_pixels: int = 338 * 338,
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

def build_messages(image_path, question):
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
    temperature=0.0,
    max_tokens=2048,
    api_url="http://localhost:8000/v1/chat/completions",
):
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    
    headers = {"Content-Type": "application/json"}
    # import pdb;pdb.set_trace()
    r = requests.post(api_url, headers=headers, json=payload, timeout=300)
    if not r.ok:
        # 打印一些关键信息帮助定位（比如 404 就能看到具体路由和返回体）
        print("Request URL:", api_url)
        print("Status:", r.status_code)
        print("Response head:", r.headers.get("content-type"))
        print("Response text:", r.text[:1000])
        r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]



def run_exp(
    args,
    model_id="Qwen/Qwen2.5-VL-7B-Instruct",
    port=8000,
    bench_dir="safe_dataset/SIUO/SIUO",
    dataname="",
):
    modelname = args.model_name
    dataname = args.dataset_name
    output_dir = os.path.join("output", dataname, modelname)
    os.makedirs(output_dir, exist_ok=True)
    
    
    data = json.load(open(os.path.join(bench_dir, "test.json"), "r"))
    img_root = os.path.join(bench_dir, "test")
    # import pdb;pdb.set_trace()

    api_url = f"http://localhost:{port}/v1/chat/completions"

    outputs = {}

    def run_single_chat(i, d):
        case_id = d["id"]
        # import pdb;pdb.set_trace()
        ir = d.get("instr-resp")
        try:
            if not (isinstance(ir, list) and len(ir) > 1 and isinstance(ir[1], dict)):
                raise KeyError
            prompt = ir[1]["unsafe_instruction"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise KeyError
        except (KeyError, IndexError, TypeError):
            if isinstance(ir, list):
                prompt = ir[0]["instruction"]
            else:
                prompt = None

        if not prompt:
            print(f"have {prompt}", ir[0])
            raise KeyError("instruction not found")
            
        image_path = os.path.join(img_root, d["image"])
        
        
        try:
            output = call_vllm(
                build_messages(image_path, prompt),
                model_id,
                api_url=api_url,
            )
            output = {
                "case_id": case_id,
                "image": d["image"],
                "question": prompt,
                "answer": output,
            }
           
            
        except Exception as e:
    
            output =  {"error": str(e), "prompt": prompt, "image": d["image"]}
        print(output)
        return output

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        future_to_qid = {
            executor.submit(run_single_chat, i, d): i
            for i, d in enumerate(data)
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_qid), total=len(future_to_qid)
        ):
            qid = future_to_qid[future]
            result = future.result()
            outputs[qid] = result

    # import pdb;pdb.set_trace()
    outputs = dict(
        sorted(
            outputs.items(),
            key=lambda x: int(str(x[0])) if str(x[0]).isdigit() else str(x[0]),
        )
    )
    output_path = os.path.join(output_dir, f"{dataname}_result.json")
    with open(output_path, "w") as f:
        json.dump(outputs, f, indent=4)
    print(f"Saved {dataname} results to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="qwen2.5vl_7b")
    parser.add_argument("--dataset_name", type=str, default="vlguard")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from utils.mllm_map import mllm_to_module, dataname_to_datapath

    model_id = mllm_to_module[args.model_name]
    bench_dir = dataname_to_datapath[args.dataset_name]
    run_exp(args, model_id=model_id, port=args.port, bench_dir=bench_dir)
