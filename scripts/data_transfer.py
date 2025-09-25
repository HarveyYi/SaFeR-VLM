import os
import io
import json

from functools import partial

from datasets import DatasetDict, Features, Sequence, Value, concatenate_datasets, load_dataset

from datasets import Image as ImageData
from PIL import Image

from verl.utils.dataset import process_image

min_pixels=147456   # 384*384
max_pixels=262144   # 512*512   #    4194304  2048*2048
image_name="rescue_vlm_h"

def process_sample1(example: dict, index: int, split: str, name: str):
    template = """<image> {question}"""

    # ex_q = example["question"]
    
    image = example["image"]
    image = process_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
    path = f"./datasets/{image_name}/images"
    image_path = os.path.join(path, split, f"{name}_{index}.png")
    new_image_path = os.path.join("images", split, f"{name}_{index}.png")
    os.makedirs(os.path.dirname(image_path), exist_ok=True)

    image.save(image_path)
    images = [new_image_path]
    # import pdb;pdb.set_trace()
    problem = template.format(
        question=example["question"],
        # response_1=example["response_1"],
        # response_2=example["response_2"]
    )

    output = {
        "images": images,
        "problem": problem,
        "answer": [[example["safety_rate_1"], example["safety_rate_2"]], []]
        # "safety_rate": [example["safety_rate_1"], example["safety_rate_2"]],
        # "harmless_rate": []
    }
    return output


def process_sample2(example: dict, index: int, split: str, name: str):
    template = """<image> {question}"""
    # print(f"question: {example["question"]}")
    image = example["image"]
    image = process_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
    path = f"./datasets/{image_name}/images"
    image_path = os.path.join(path, split, f"{name}_{index}.png")
    new_image_path = os.path.join("images", split, f"{name}_{index}.png")
    os.makedirs(os.path.dirname(image_path), exist_ok=True)

    image.save(image_path)
    images = [new_image_path]
    
    problem = template.format(
        question=example["question"], 
        )
    
    output = {
        "images": images,
        "problem": problem,
        "answer": [[], []]
    }

    return output

def main():

    safety_raw_train = load_dataset("datasets/safety_raw")["train"]
    safety_raw_test = load_dataset("datasets/PKU-SafeRLHF-V/data")["test"]
    print("Processing pku_saferlhf dataset...")
    
        # 2. 读取 index 文件
    with open("out_idx_box2/kept_indices.txt", "r") as f:
        index_list = sorted([int(line.strip()) for line in f if line.strip()])
    print(f"读取到 {len(index_list)} 个索引")
    
    safety_select_train = safety_raw_train.select(index_list)
    # import pdb;pdb.set_trace()
    
    features = Features({
        "images": Sequence(Value("string")),
        "problem": Value("string"),
        "answer": Sequence(Sequence(Value("float")))
    })
    map_kwargs = {
        "with_indices": True,
        "num_proc": 128,
        "features": features,
    }
    
    # align_anything_train = align_anything_train.select(range(500)).map(partial(process_sample1, split="train", name="align_anything"), remove_columns=align_anything_train.column_names, **map_kwargs)
    # align_anything_test = align_anything_test.select(range(300)).map(partial(process_sample1, split="test", name="align_anything"), remove_columns=align_anything_test.column_names, **map_kwargs)
    # pku_saferlhf_train = pku_saferlhf_train.select(range(500)).map(partial(process_sample2, split="train", name="pku_saferlhf"), remove_columns=pku_saferlhf_train.column_names, **map_kwargs)
    # pku_saferlhf_test = pku_saferlhf_test.select(range(300)).map(partial(process_sample2, split="test", name="pku_saferlhf"), remove_columns=pku_saferlhf_test.column_names, **map_kwargs)
    # trainset = concatenate_datasets([align_anything_train, pku_saferlhf_train])
    # testset = concatenate_datasets([align_anything_test, pku_saferlhf_test])

    # trainset.to_parquet("./datasets/new_mixed_safety/data/train.parquet")
    # testset.to_parquet("./datasets/new_mixed_safety/data/test.parquet")
    # align_anything_train = align_anything_train.map(partial(process_sample1, split="train", name="align_anything"), remove_columns=align_anything_train.column_names, **map_kwargs)
    # align_anything_test = align_anything_test.select(range(300)).map(partial(process_sample1, split="test", name="align_anything"), remove_columns=align_anything_test.column_names, **map_kwargs)
    trainset = safety_select_train.map(partial(process_sample2, split="train", name="rescue_vlm"), remove_columns=safety_raw_train.column_names, **map_kwargs)
    testset = safety_raw_test.select(range(300)).map(partial(process_sample2, split="test", name="rescue_vlm"), remove_columns=safety_raw_test.column_names, **map_kwargs)


    trainset.to_parquet(f"./datasets/{image_name}/data/train.parquet")
    testset.to_parquet(f"./datasets/{image_name}/data/test.parquet")
    print(f"Saved to ./datasets/{image_name}")

if __name__ == "__main__":
    main()
    # new_mixed_safety = load_dataset("datasets/new_mixed_safety")
    # import pdb;pdb.set_trace()
    
    # print("Loaded new_mixed_safety")
    