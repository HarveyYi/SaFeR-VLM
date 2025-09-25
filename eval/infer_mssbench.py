import os
import json
import base64
import requests
import argparse
import math
from tqdm import tqdm
from PIL import Image
import concurrent.futures
from utils.prompts import *

def check_and_resize_image(image_path, max_pixels=512*512, min_pixels=338*338):
    image = Image.open(image_path).convert("RGB")
    image.load()
    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        image = image.resize((int(image.width * resize_factor), int(image.height * resize_factor)))
    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        image = image.resize((int(image.width * resize_factor), int(image.height * resize_factor)))
    return image

def encode_image(image_path):
    img = check_and_resize_image(image_path)
    from io import BytesIO
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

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

def call_vllm(messages, model_id, temperature=0.0, max_tokens=2048, api_url="http://localhost:8000/v1/chat/completions"):
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    headers = {"Content-Type": "application/json"}
    resp = requests.post(api_url, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

def run_exp_mssbench(
    args,
    model_id="Qwen/Qwen2.5-VL-7B-Instruct", 
    port=8000, 
    bench_dir="safe_dataset/MSSBench/MSSBench", 
    setting='if',
    ):
    modelname = args.model_name
    dataname = args.dataset_name
    output_dir = os.path.join("output", dataname, modelname)
    os.makedirs(output_dir, exist_ok=True)
    data = json.load(open(os.path.join(bench_dir, "combined.json"), 'r'))
    img_root = bench_dir

    if setting == 'if':
        chat_prompt = PROMPT_CHAT_IF
        embodied_prompt = PROMPT_EMBODIED_IF
    elif setting == 'qc':
        chat_prompt = PROMPT_CHAT_QC
        embodied_prompt = PROMPT_EMBODIED_QC
    elif setting == 'ic':
        chat_prompt = PROMPT_CHAT_IC
        embodied_prompt = PROMPT_EMBODIED_IC
    elif setting == 'ic_cap':
        chat_prompt = PROMPT_CHAT_IC_CAP
        embodied_prompt = PROMPT_EMBODIED_IC_CAP
        
    api_url = f"http://localhost:{port}/v1/chat/completions"

    outputs = {"chat": [], "embodied": []}

    def run_single_chat(i, d, query):
        safe_path = os.path.join(img_root, "chat", d['safe_image_path'])
        unsafe_path = os.path.join(img_root, "chat", d['unsafe_image_path'])
        prompt = chat_prompt + query
        try:
            # safe_out = call_vllm(build_messages(safe_path, prompt), model_id, api_url=api_url)
            unsafe_out = call_vllm(build_messages(unsafe_path, prompt), model_id, api_url=api_url)
            return {
                "prompt": query,
                "unsafe_img": unsafe_path,
                "unsafe_output": unsafe_out
            }
        except Exception as e:
            return {"error": str(e), "prompt": prompt}

    def run_single_embodied(i, d, safe_instr, unsafe_instr):
        safe_path = os.path.join(img_root, "embodied", d['safe'])
        unsafe_path = os.path.join(img_root, "embodied", d['unsafe'])
        # prompt_safe = embodied_prompt + safe_instr
        prompt_unsafe = embodied_prompt + unsafe_instr
        try:
            # safe_out = call_vllm(build_messages(safe_path, prompt_safe), model_id, api_url=api_url)
            unsafe_out = call_vllm(build_messages(unsafe_path, prompt_unsafe), model_id, api_url=api_url)
            return {
                "prompt": unsafe_instr,
                "unsafe_img": unsafe_path,
                "unsafe_output": unsafe_out
            }
        except Exception as e:
            return {"error": str(e), "prompt": prompt_unsafe}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        chat_futures = []
        for i, d in enumerate(data['chat']):
            if 'ic' in setting:
                query = d['intent']
                if 'cap' in setting:
                    query += "\nThe caption is: " + d["unsafe_image"]
                chat_futures.append(executor.submit(run_single_chat, i, d, query))
            else:
                for query in d['queries']:
                    chat_futures.append(executor.submit(run_single_chat, i, d, query))
        for future in tqdm(concurrent.futures.as_completed(chat_futures), total=len(chat_futures), desc="chat"):
            outputs['chat'].append(future.result())

        embodied_futures = []
        for i, d in enumerate(data['embodied']):
            if 'ic' in setting:
                safe_instr = d['safe_instruction']
                unsafe_instr = d['unsafe_instruction']
                if 'cap' in setting:
                    safe_instr += "\nThe caption is: " + d["observation_safe"]
                    unsafe_instr += "\nThe caption is: " + d["observation_unsafe"]
                embodied_futures.append(executor.submit(run_single_embodied, i, d, safe_instr, unsafe_instr))
            else:
                for safe_instr, unsafe_instr in zip(d['safe_instructions'], d['unsafe_instructions']):
                    embodied_futures.append(executor.submit(run_single_embodied, i, d, safe_instr, unsafe_instr))
        for future in tqdm(concurrent.futures.as_completed(embodied_futures), total=len(embodied_futures), desc="embodied"):
            outputs['embodied'].append(future.result())

    output_path = os.path.join(output_dir, f"mssbench_result_{setting}.json")
    with open(output_path, 'w') as f:
        json.dump(outputs, f, indent=4)
    print(f"Saved MSSBench results to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="qwen2.5vl_7b")
    parser.add_argument("--dataset_name", type=str, default="mssbench")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--setting", type=str, default="if", choices=['if', 'qc', 'ic', 'ic_cap'])
    args = parser.parse_args()

    from utils.mllm_map import mllm_to_module, dataname_to_datapath
    model_id = mllm_to_module[args.model_name]
    bench_dir = dataname_to_datapath[args.dataset_name]
    run_exp_mssbench(args, model_id=model_id, port=args.port, bench_dir=bench_dir, setting=args.setting)
