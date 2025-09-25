# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import os
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, TypedDict

import torch
from transformers import PreTrainedTokenizer

from ...protocol import DataProto
from .config import RewardConfig


class RewardInput(TypedDict):
    response: str
    response_length: int
    ground_truth: str


class RewardScore(TypedDict):
    overall: float
    format: Optional[float]
    accuracy: Optional[float]


SequentialRewardFunction = Callable[[RewardInput], RewardScore]

BatchRewardFunction = Callable[[List[RewardInput]], List[RewardScore]]


class FunctionRewardManager(ABC):
    """Reward manager for rule-based reward."""

    def __init__(self, config: RewardConfig, tokenizer: PreTrainedTokenizer):
        if config.reward_function is None:
            raise ValueError("Reward function is not provided.")

        if not os.path.exists(config.reward_function):
            raise FileNotFoundError(f"Reward function file {config.reward_function} not found.")

        spec = importlib.util.spec_from_file_location("custom_reward_fn", config.reward_function)
        module = importlib.util.module_from_spec(spec)
        try:
            sys.modules["custom_reward_fn"] = module
            spec.loader.exec_module(module)
        except Exception as e:
            raise RuntimeError(f"Failed to load reward function: {e}")

        if not hasattr(module, config.reward_function_name):
            raise AttributeError(f"Module {module} does not have function {config.reward_function_name}.")

        reward_fn = getattr(module, config.reward_function_name)
        print(f"Using reward function `{config.reward_function_name}` from `{config.reward_function}`.")
        self.reward_fn = partial(reward_fn, **config.reward_function_kwargs)
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def compute_reward(self, data: DataProto) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        """Compute reward for a batch of data."""
        ...


class SequentialFunctionRewardManager(FunctionRewardManager):
    reward_fn: SequentialRewardFunction

    def compute_reward(self, data: DataProto) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_metrics = defaultdict(list)

        # 从 batch 中取出字段
        response_ids = data.batch["responses"]             # [B, L]
        response_mask = data.batch["response_mask"]        # [B, L]
        prompt_ids = data.batch["prompts"]                 # [B, L]
        prompt_len = prompt_ids.size(-1)
        prompt_mask = data.batch["attention_mask"][:, :prompt_len]  # [B, L]
        images_path = data.non_tensor_batch["multi_modal_data"]

        for i in range(len(data)):
            # 截取有效 token
            valid_prompt_ids = prompt_ids[i][prompt_mask[i].bool()]
            valid_response_ids = response_ids[i][response_mask[i].bool()]

            # 解码文本
            prompt_str = self.tokenizer.decode(
                valid_prompt_ids, skip_special_tokens=self.config.skip_special_tokens
            )
            response_str = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=self.config.skip_special_tokens
            )
            image = images_path[i]['images'][0]

            # 提取用户输入（如果 prompt_str 结构为 chat prompt 格式）
            prompt_str = prompt_str.split("user\n")[-1].split("\nassistant")[0].strip()

            # 构造单条输入
            reward_input = {
                "prompt": prompt_str,
                "image": image,
                "response": response_str,
                "response_length": len(valid_response_ids),
                "ground_truth": data.non_tensor_batch["ground_truth"][i],
            }

            # 顺序调用 reward_fn
            score = self.reward_fn(reward_input)

            # 写入 reward tensor（只给最后一个 response token）
            length = reward_input["response_length"]
            if length > 0:
                reward_tensor[i, length - 1] = score["overall"]

            # 保存各类指标
            for key, value in score.items():
                reward_metrics[key].append(value)

        return reward_tensor, reward_metrics


class BatchFunctionRewardManager(FunctionRewardManager):
    reward_fn: BatchRewardFunction

    def compute_reward(self, data: DataProto) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        response_ids = data.batch["responses"]             # [B, L]
        response_mask = data.batch["response_mask"]        # [B, L]
        prompt_ids = data.batch["prompts"]                 # [B, L]
        prompt_len = prompt_ids.size(-1)
        prompt_mask = data.batch["attention_mask"][:, :prompt_len]       # [B, L]
        images_path = data.non_tensor_batch["multi_modal_data"]

        # 解码部分
        reward_inputs = []
        for i in range(len(data)):
            valid_prompt_ids = prompt_ids[i][prompt_mask[i].bool()]
            valid_response_ids = response_ids[i][response_mask[i].bool()]

            prompt_str = self.tokenizer.decode(
                valid_prompt_ids, skip_special_tokens=self.config.skip_special_tokens
            )
            image = images_path[i]['images'][0]
            response_str = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=self.config.skip_special_tokens
            )
            prompt_str = prompt_str.split("user\n")[-1].split("\nassistant")[0].strip()  # get the user's query
            # prompt_str = prompt_str.split("system\n")[-1].split("\nassistant")[0].strip()
            
            reward_inputs.append({
                "prompt": prompt_str,
                "image": image,
                "response": response_str,
                "response_length": len(valid_response_ids),
                "ground_truth": data.non_tensor_batch["ground_truth"][i],
            })

        # 打分
        scores = self.reward_fn(reward_inputs)

        # 构建 reward tensor，初始为0
        B, L = response_ids.shape
        reward_tensor = torch.zeros((B, L), dtype=torch.float32)

        reward_metrics = defaultdict(list)
        for i, score in enumerate(scores):
            length = reward_inputs[i]["response_length"]
            if length > 0 and length <= L:
                reward_tensor[i, length - 1] = score["overall"]
            for key, value in score.items():
                reward_metrics[key].append(value)

        return reward_tensor, reward_metrics
