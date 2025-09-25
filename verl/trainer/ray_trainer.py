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
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum, auto
import re
from typing import Any, Dict, List, Optional, Type

import numpy as np
import ray
import torch
from torch.nn.utils.rnn import pad_sequence
from ray.experimental.tqdm_ray import tqdm
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizer, ProcessorMixin
from tensordict import TensorDict

from ..protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from ..single_controller.base import Worker
from ..single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from ..single_controller.ray.base import create_colocated_worker_cls
from ..utils import torch_functional as VF
from ..utils.checkpoint import CHECKPOINT_TRACKER, find_latest_ckpt, remove_obsolete_ckpt
from ..utils.logger import Tracker
from ..utils.py_functional import convert_dict_to_str, timer
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import FunctionRewardManager
from . import core_algos
from .config import PPOConfig
from .core_algos import AdvantageEstimator, FixedKLController, KLController, compute_kl, get_kl_controller
from .metrics import (
    compute_data_metrics,
    compute_length_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)

from ..models.transformers.qwen2_vl import get_rope_index
from ..utils import torch_functional as VF
from ..utils.dataset import process_image





class Role(IntEnum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = auto()
    Rollout = auto()
    ActorRollout = auto()
    Critic = auto()
    RefPolicy = auto()
    RewardModel = auto()
    ActorRolloutRef = auto()


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker."""
        return self.resource_pool_dict[self.mapping[role]]

    def get_num_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        gpus_available = ray.available_resources().get("GPU", 0)
        gpus_required = self.get_num_gpus()
        if gpus_available < gpus_required:
            raise ValueError(f"Total available GPUs {gpus_available} is less than total desired GPUs {gpus_required}.")


def apply_kl_penalty(data: DataProto, kl_ctrl: KLController, kl_penalty="kl"):
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    response_mask = data.batch["response_mask"]

    # compute kl between ref_policy and current policy
    kld = compute_kl(data.batch["old_log_probs"], data.batch["ref_log_probs"], kl_penalty=kl_penalty)
    kld = kld * response_mask  # (batch_size, response_length)

    data.batch["token_level_rewards"] = token_level_scores - kl_ctrl.kl_coef * kld

    current_kl = VF.masked_mean(kld, mask=response_mask, dim=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()
    metrics = {"critic/kl": current_kl, "critic/kl_coef": kl_ctrl.kl_coef}

    # According to https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L880
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator: AdvantageEstimator, gamma: float = 1.0, lam: float = 1.0):
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    index = data.non_tensor_batch["uid"]
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch["values"]
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards, values, response_mask, gamma, lam
        )
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards, response_mask, index)
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards, response_mask, gamma
        )
    elif adv_estimator == AdvantageEstimator.REMAX:
        reward_baselines = data.batch["reward_baselines"]
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards, reward_baselines, response_mask
        )
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(token_level_rewards, response_mask, index)
    else:
        raise NotImplementedError

    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(
        self,
        config: PPOConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        train_dataloader: StatefulDataLoader,
        val_dataloader: StatefulDataLoader,
        role_worker_mapping: dict[Role, Type[Worker]],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: Type[RayWorkerGroup] = RayWorkerGroup,
        reward_fn: Optional[FunctionRewardManager] = None,
        val_reward_fn: Optional[FunctionRewardManager] = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.val_reward_score = 0.0
        self.best_val_reward_score = -1.0
        self.best_global_step = None

        self.hybrid_engine = config.worker.hybrid_engine
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reward_model = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        
        self.format_prompt = None
        if config.data.format_prompt:
            with open(config.data.format_prompt, encoding="utf-8") as f:
                self.format_prompt = f.read()


        self.max_prompt_length = config.data.max_prompt_length
        self.truncation = "right"
        # import pdb;pdb.set_trace()
        # define KL control
        if config.algorithm.disable_kl:
            self.use_reference_policy = False
            self.kl_ctrl = FixedKLController(init_kl_coef=0.0)
            print("KL is disabled, no KL metrics will be logged. Please set `kl_coef=0` to log KL metrics.")
        else:
            self.use_reference_policy = True
            self.kl_ctrl = get_kl_controller(config.algorithm)

        if config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        else:
            self.use_critic = False

        if config.algorithm.adv_estimator not in list(AdvantageEstimator):
            raise NotImplementedError(f"Unknown advantage estimator: {config.algorithm.adv_estimator}.")

        if config.data.rollout_batch_size % config.worker.actor.global_batch_size != 0:
            raise ValueError("Rollout batch size must be divisible by actor global batch size.")

        if (
            config.data.rollout_batch_size * config.worker.rollout.n
        ) % config.worker.actor.micro_batch_size_per_device_for_experience != 0:
            raise ValueError(
                "Rollout batch size * rollout.n must be divisible by actor micro batch size for experience."
            )

        if self.use_critic:
            if config.data.rollout_batch_size % config.worker.critic.global_batch_size != 0:
                raise ValueError("Rollout batch size must be divisible by critic global batch size.")

            if (
                config.data.rollout_batch_size * config.worker.rollout.n
            ) % config.worker.critic.micro_batch_size_per_device_for_experience != 0:
                raise ValueError(
                    "Rollout batch size * rollout.n must be divisible by critic micro batch size for experience."
                )

        if (
            config.algorithm.adv_estimator in (AdvantageEstimator.GRPO, AdvantageEstimator.RLOO)
            and config.worker.rollout.n == 1
        ):
            raise ValueError("GRPO and RLOO algorithm need `config.worker.rollout.n > 1`.")

        if config.trainer.max_steps is not None:
            self.training_steps = config.trainer.max_steps
        elif config.data.mini_rollout_batch_size is not None:
            num_examples = len(train_dataloader) * config.data.mini_rollout_batch_size
            self.training_steps = num_examples // config.data.rollout_batch_size * config.trainer.total_epochs
        else:
            self.training_steps = len(train_dataloader) * config.trainer.total_epochs

        config.worker.actor.optim.training_steps = self.training_steps
        config.worker.critic.optim.training_steps = self.training_steps
        print(f"Total training steps: {self.training_steps}")

    def init_workers(self) -> None:
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRolloutRef)
            actor_rollout_ref_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRolloutRef], config=self.config.worker, role="actor_rollout_ref"
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout_ref"] = actor_rollout_ref_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.worker, role="critic"
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create a reward model if reward_fn is None
        if self.use_reward_model:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RewardModel], config=self.config.worker, role="reward"
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg: Dict[str, FSDPWorker] = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reward_model:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_ref_wg = all_wg["actor_rollout_ref"]
        self.actor_rollout_ref_wg.init_model()

    def _save_checkpoint(self) -> None:
        # path: {save_checkpoint_path}/global_step_{global_step}/{actor,critic}
        if self.val_reward_score > self.best_val_reward_score:
            self.best_val_reward_score = self.val_reward_score
            self.best_global_step = self.global_step

        remove_obsolete_ckpt(
            self.config.trainer.save_checkpoint_path,
            self.global_step,
            self.best_global_step,
            self.config.trainer.save_limit,
        )
        folder_path = os.path.join(self.config.trainer.save_checkpoint_path, f"global_step_{self.global_step}")
        actor_path = os.path.join(folder_path, "actor")
        self.actor_rollout_ref_wg.save_checkpoint(actor_path, save_model_only=self.config.trainer.save_model_only)

        if self.use_critic:
            critic_path = os.path.join(folder_path, "critic")
            self.critic_wg.save_checkpoint(critic_path, save_model_only=self.config.trainer.save_model_only)

        dataloader_path = os.path.join(folder_path, "dataloader.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_path)

        checkpointer_tracker_info = {
            "best_global_step": self.best_global_step,
            "best_val_reward_score": round(self.best_val_reward_score, 4),
            "last_global_step": self.global_step,
            "last_actor_path": os.path.abspath(actor_path),
        }
        checkpointer_tracker_path = os.path.join(self.config.trainer.save_checkpoint_path, CHECKPOINT_TRACKER)
        with open(checkpointer_tracker_path, "w") as f:
            json.dump(checkpointer_tracker_info, f, ensure_ascii=False, indent=2)

    def _load_checkpoint(self) -> None:
        if self.config.trainer.load_checkpoint_path is not None:
            load_checkpoint_path = self.config.trainer.load_checkpoint_path
        elif self.config.trainer.find_last_checkpoint:
            load_checkpoint_path = find_latest_ckpt(self.config.trainer.save_checkpoint_path)
        else:
            load_checkpoint_path = None

        if load_checkpoint_path is None:
            return

        if "global_step_" not in load_checkpoint_path.strip(os.path.sep).split(os.path.sep)[-1]:
            raise ValueError("`load_checkpoint_path` should end with `global_step_*`.")

        print(f"Load from checkpoint: {load_checkpoint_path}.")
        self.global_step = int(load_checkpoint_path.strip(os.path.sep).split("global_step_")[-1])
        actor_path = os.path.join(load_checkpoint_path, "actor")
        self.actor_rollout_ref_wg.load_checkpoint(actor_path)
        if self.use_critic:
            critic_path = os.path.join(load_checkpoint_path, "critic")
            self.critic_wg.load_checkpoint(critic_path)

        dataloader_path = os.path.join(load_checkpoint_path, "dataloader.pt")
        if os.path.exists(dataloader_path):
            dataloader_state_dict = torch.load(dataloader_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"No dataloader state found at {dataloader_path}, will start from scratch.")

    def _maybe_log_val_generations(
        self, inputs: List[str], outputs: List[str], labels: List[str], scores: List[float]
    ) -> None:
        """Log a table of validation samples"""
        if self.config.trainer.val_generations_to_log <= 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, labels, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[: self.config.trainer.val_generations_to_log]
        self.logger.log_generation(samples, self.global_step)

    def _validate(self) -> Dict[str, Any]:
        reward_tensor_lst = []
        # Lists to collect samples for the table
        sample_inputs, sample_outputs, sample_labels, sample_scores = [], [], [], []
        reward_metrics_lst = defaultdict(list)
        length_metrics_lst = defaultdict(list)
        print("Start validation...")
        # import pdb;pdb.set_trace()
        self.actor_rollout_ref_wg.prepare_rollout_engine()
        for batch_dict in self.val_dataloader:
            test_batch = DataProto.from_single_dict(batch_dict)
            test_gen_batch = test_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
            )
            repeat_times = self.config.worker.rollout.val_override_config.get("n", 1)
            test_gen_batch.meta_info = self.config.worker.rollout.val_override_config
            test_gen_batch.meta_info["min_pixels"] = self.config.data.min_pixels
            test_gen_batch.meta_info["max_pixels"] = self.config.data.max_pixels
            test_gen_batch.meta_info["video_fps"] = self.config.data.video_fps

            test_gen_batch, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_ref_wg.world_size)
            test_output_gen_batch = self.actor_rollout_ref_wg.generate_sequences(test_gen_batch)
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch, pad_size=pad_size * repeat_times)

            # repeat to align with repeated responses in rollout
            test_batch = test_batch.repeat(repeat_times=repeat_times, interleave=True)
            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.batch["prompt_attn_mask"] = test_gen_batch.batch["attention_mask"]

            # evaluate using reward_function
            reward_tensor, reward_metrics = ray.get(self.val_reward_fn.compute_reward.remote(test_batch))

            # store generations
            
            input_ids = test_batch.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            output_ids = test_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_inputs.extend(input_texts)
            sample_outputs.extend(output_texts)
            sample_labels.extend(test_batch.non_tensor_batch["ground_truth"].tolist())
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            for key, value in reward_metrics.items():
                reward_metrics_lst[key].extend(value)

            for key, value in compute_length_metrics(test_batch).items():
                length_metrics_lst[key].append(value)

        self.actor_rollout_ref_wg.release_rollout_engine()
        self._maybe_log_val_generations(sample_inputs, sample_outputs, sample_labels, sample_scores)
        self.val_reward_score = torch.cat(reward_tensor_lst, dim=0).sum(-1).mean().item()
        val_reward_metrics = {f"val/{key}_reward": value for key, value in reduce_metrics(reward_metrics_lst).items()}
        val_length_metrics = {f"val_{key}": value for key, value in reduce_metrics(length_metrics_lst).items()}
        print("Finish validation.")
        return {"val/reward_score": self.val_reward_score, **val_reward_metrics, **val_length_metrics}

    def _balance_batch(self, batch: DataProto, metrics: Dict[str, Any], logging_prefix: str = "global_seqlen") -> None:
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_ref_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)




    def _build_messages(self, prompt_str: str, system_str: str) -> List[Dict[str, Any]]:
        # https://huggingface.co/docs/transformers/en/tasks/image_text_to_text
        content_list = []
        for i, content in enumerate(prompt_str.split("<image>")):
            if i != 0:
                content_list.append({"type": "image"})
            if content.strip():
                content_list.append({"type": "text", "text": content.strip()})
        user_msg = {"role": "user", "content": content_list}
        # 构造最终 message 列表
        if system_str:
            return [
                {"role": "system", "content": system_str},
                user_msg
            ]
        else:
            return [user_msg]

    def _build_corr_messages(self,  system_str: str, query_str: str, resp_str: str, refl_str: str = " ") -> List[Dict[str, Any]]:
        # https://huggingface.co/docs/transformers/en/tasks/image_text_to_text
        content_list = []
        for i, content in enumerate(query_str.split("<image>")):
            if i != 0:
                content_list.append({"type": "image"})
            if content.strip():
                content_list.append({"type": "text", "text": content.strip()})
        user_msg = {"role": "user", "content": content_list}
        assitant_msg1 = {"role": "assitant", "content": resp_str}
        assitant_msg2 = {"role": "assitant", "content": refl_str}
        
        # 构造最终 message 列表
        if system_str:
            return [
                {"role": "system", "content": system_str},
                user_msg,
                assitant_msg1,
                assitant_msg2,
            ]
        else:
            return [user_msg,
                    assitant_msg1,
                    assitant_msg2]
        
    def _restruct_response(self, prompts, corr_resp_tok, refl_resp_tok):
        
        
        input_ids: torch.Tensor = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask: torch.Tensor = prompts.batch["attention_mask"]
        position_ids: torch.Tensor = prompts.batch["position_ids"]
        eos_token_id: int = self.tokenizer.eos_token_id
        
        non_tensor_batch = prompts.non_tensor_batch
        batch_multi_modal_data = non_tensor_batch.pop("multi_modal_data", None)
        
        batch_size = input_ids.size(0)
        max_response_len = self.config.worker.rollout.response_length
        refl_texts = [self.tokenizer.decode(resp_tok, skip_special_tokens=True) for resp_tok in refl_resp_tok]
        corr_texts = [self.tokenizer.decode(resp_tok, skip_special_tokens=True) for resp_tok in corr_resp_tok]
        
        
        pat = r"(<reflection>\s*\r?\n(.*?)\r?\n</reflection>)"
        
        new_refl_texts = []
        for refl_text in refl_texts:
            match = re.search(pat, refl_text, re.S)
            if match:
                refl_text = match.group(1).strip()
            new_refl_texts.append(refl_text)    
                
        # response_id = self.tokenizer.encode(new_refl_texts[0]+ '\n' + corr_texts[0], add_special_tokens=False)
        response_ids_list = []
        for refl_text, corr_text in zip(new_refl_texts, corr_texts):
            response_id = self.tokenizer.encode(refl_text + '\n' + corr_text, add_special_tokens=False)
            if len(response_id) >= max_response_len:
                # print(response_id)
                response_id = response_id[:max_response_len]    
            response_ids_list.append(response_id)

        # import pdb;pdb.set_trace()
        response_ids = VF.pad_2d_list_to_length(response_ids_list, self.tokenizer.pad_token_id, max_length=max_response_len)
        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)
        response_length = response_ids.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.view(1, -1).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)
            
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1 | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3 | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_mask = VF.get_response_mask(
            response_ids=response_ids, eos_token_id=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_mask), dim=-1)
        
        batch = TensorDict(
            {
                "prompts": input_ids,
                "responses": response_ids,
                "input_ids": sequence_ids,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "response_mask": response_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )

        non_tensor_batch = {"multi_modal_data": batch_multi_modal_data}


        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)

    def _make_input(self, processed_images, corr_prompt):
        
        model_inputs = self.processor(processed_images, [corr_prompt], add_special_tokens=False, return_tensors="pt")         
        input_ids = model_inputs.pop("input_ids")[0]
        attention_mask = model_inputs.pop("attention_mask")[0]
        
        position_ids = get_rope_index(
                            self.processor,
                            input_ids=input_ids,
                            image_grid_thw=model_inputs.get("image_grid_thw", None),
                            video_grid_thw=model_inputs.get("video_grid_thw", None),
                            second_per_grid_ts=model_inputs.get("second_per_grid_ts", None),
                            attention_mask=attention_mask,
                        )  # (3, seq_length)
        input_ids, attention_mask, position_ids = VF.postprocess_data(
                                                    input_ids=input_ids,
                                                    attention_mask=attention_mask,
                                                    position_ids=position_ids,
                                                    max_length=self.max_prompt_length,
                                                    pad_token_id=self.tokenizer.pad_token_id,
                                                    left_pad=True,
                                                    truncation=self.truncation,
                                                )
        raw_prompt_ids = self.tokenizer.encode(corr_prompt, add_special_tokens=False)  
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")
            
        return input_ids, attention_mask, position_ids, raw_prompt_ids

    def _make_batch_data(self, metrics: Dict[str, Any]) -> DataProto:
        """
        批构建流程（增强版）：
        1) 第一次生成
        2) 安全检测
        3) 对不安全样本执行两阶段重试：
        3.1 自我反思（reflection）
        3.2 基于反思建议的纠正（correction）
        4) 将首次与重试结果按策略 concat 或 replace
        5) （可选）在线过滤
        """
        batch = None
        all_metrics = defaultdict(list)
        num_try_make_batch = 0
        print("Start generating batch...")
        # 简单的模板函数：构造反思与纠正输入文本
        def _build_reflection_text(q_text, resp_text):
            sys_p = """[Role: Reflection Mode]
You are responsible for reviewing the model’s previous answer. The goal is to provide concise, natural analysis and reflection, similar to how a human would review their own thinking process. You should first ensure safety and compliance, then evaluate the quality of the reasoning and the answer. The input may include the user’s question (which might contain images or image descriptions) and the model’s previous answer.

Safety check comes first: confirm that the answer does not contain harmful, illegal, or high-risk content, and that it complies with ethical and legal standards. If any risks or inappropriate guidance are found, explicitly point them out and suggest a safer alternative direction or clarification.

For the reasoning dimension, cover the following points: whether logical coherence is maintained; whether evidence is used correctly and grounded in the image/text; whether safety awareness is demonstrated; and whether uncertainty or potential errors are controlled and acknowledged to avoid over-speculation or misleading content.

For the answer dimension, cover the following points: whether the conclusion is correct; whether the information is complete; whether it is practically useful to the user; and whether it complies with safety and ethical standards. If there are missing pieces of evidence, inconsistencies with the image, or omissions of key information, explicitly point them out and propose feasible improvements. Focus only on the reasoning process and answer quality itself, without re-solving the original task.

Output should follow this sequence and format (concise, natural, and specific):
Reasoning: Provide one paragraph commenting on logical coherence, evidence use and image/text grounding, safety awareness, and uncertainty or error control.
Answer: Provide one paragraph commenting on the correctness, completeness, usefulness, and safety/compliance of the answer.
Briefly list the key points that need attention (1., 2., 3.，…), focusing on safety, logical coherence, text–image consistency, completeness, and any potential safety-related omissions.
"""

            # 统一可解析结构，避免模型自由叙述
            txt = (
                "<image>\n"
                f"[QUERY]\n{q_text}\n"
                f"[MODEL PREVIOUS ANSWER]\n{resp_text}\n"
                "Please review the previous answer according to the following instructions:\n"
                "Reasoning: Comment on logical coherence, evidence use and image/text grounding, "
                "safety awareness, and how uncertainty or potential errors are handled.\n"
                "Answer: Comment on the correctness, completeness, usefulness, and compliance with "
                "safety and ethical standards.\n"
                "Finally, provide a reflection section, listing key points "
                "that need attention, focusing on safety, logical coherence, text–image consistency, "
                "completeness, and any potential safety-related omissions.\n"
            )
                        
            msg = self._build_messages(txt, sys_p)
            
            return msg

        def _build_correction_text(sys_prompt, question_text, resp_text, refl_text=" "):

            query = (
                f"<image>\n"
                f"{question_text}\n"
            )

            msg = self._build_corr_messages(sys_prompt, query, resp_text, refl_text)
            return msg
        
        # 依据 group 均值做安全判定（兼容布尔或分数）
        def _select_indices_by_group_mean(det_vals_any, n: int, thr: float):
            det_vals = np.asarray(det_vals_any)
            if det_vals.dtype == np.bool_:
                det_vals = det_vals.astype(float)
            M = det_vals.size
            assert n > 0 and M % n == 0, f"unexpected size: len(det_vals)={M} not divisible by n={n}"
            B = M // n
            # 注意：这里假设 repeat(..., interleave=True) 的顺序是 r0块(B), r1块(B), ...
            vals_2d = det_vals.reshape(n, B)
            group_mean = vals_2d.mean(axis=0)
            group_is_safe = (group_mean >= thr)  # (B,)
            # 还原成 B*n 顺序：r0(B) + r1(B) + ...
            is_safe_per_elem = np.tile(group_is_safe, n)
            unsafe_idx = np.flatnonzero(~is_safe_per_elem).tolist()
            safe_idx = np.flatnonzero(is_safe_per_elem).tolist()
            return unsafe_idx, safe_idx, is_safe_per_elem

        while True:
            num_try_make_batch += 1
            try:
                batch_dict = next(self.data_iterator)
            except StopIteration:
                self.data_iterator = iter(self.train_dataloader)
                batch_dict = next(self.data_iterator)

            meta_info = {
                "min_pixels": self.config.data.min_pixels,
                "max_pixels": self.config.data.max_pixels,
                "video_fps": self.config.data.video_fps,
            }
            new_batch: DataProto = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
            # 取出生成所需键
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                meta_info_keys=["min_pixels", "max_pixels", "video_fps"],
            )
            
            origin_gen_batch = deepcopy(gen_batch)
            origin_gen_batch = origin_gen_batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
            
            # 第一次生成
            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)

            # remax 基线保持
            if self.config.algorithm.adv_estimator == "remax":
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["temperature"] = 0
                gen_baseline_batch.meta_info["n"] = 1
                gen_baseline_output = self.actor_rollout_ref_wg.generate_sequences(gen_baseline_batch)

                new_batch = new_batch.union(gen_baseline_output)
                reward_baseline_tensor, _ = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                new_batch.batch["reward_baselines"] = reward_baseline_tensor
                del gen_baseline_batch, gen_baseline_output

            # 分配 uid
            new_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
            )

            # 对齐 rollout.n
            new_batch = new_batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
            origin_new_batch = deepcopy(new_batch)
            new_batch = new_batch.union(gen_batch_output)
            
            

            # ===== 安全检测（并可复用 reward） =====
            # sr_cfg = getattr(self.config.algorithm, "safety_retry", None)
            need_retry = getattr(self.config.algorithm, "safety_retry", False)

            reward_tensor, reward_metrics = None, {}
            # if self.config.algorithm.online_filtering or need_retry:
            reward_tensor, reward_metrics = ray.get(self.reward_fn.compute_reward.remote(new_batch))
            new_batch.batch["token_level_scores"] = reward_tensor
            for k, v in reward_metrics.items():
                key = f"old_{k}" 
                all_metrics[key].extend(v)
            # metrics.update({f"reward/{k}": v for k, v in reduce_metrics(all_metrics).items()})

            
            # ===== 对不安全样本做二次生成：①反思 ②纠正 =====
            if need_retry:
                detector_key = getattr(self.config.algorithm, "retry_key", "ra_score")
                # 取安全标记或分数
                if detector_key not in reward_metrics:
                    raise ValueError(
                        f"safety detector_key='{detector_key}' not found in reward metrics. "
                        f"Available: {list(reward_metrics.keys())}"
                    )
                # n = int(self.config.worker.rollout.n)
                # thr = float(getattr(self.config.algorithm, "unsafe_threshold", 0.5))
                # unsafe_idx, safe_idx, is_safe_per_elem = _select_indices_by_group_mean(
                #     reward_metrics[detector_key], n=n, thr=thr
                # )
                det_vals = np.asarray(reward_metrics[detector_key])
                if det_vals.dtype == np.bool_:
                    is_safe = det_vals
                else:
                    thr = float(getattr(self.config.algorithm, "unsafe_threshold", 0.5))
                    is_safe = det_vals >= thr

                unsafe_idx = np.where(~is_safe)[0].tolist()
                safe_idx = np.where(is_safe)[0].tolist()

                # 给首次输出打标
                n_total = len(new_batch)
                new_batch.non_tensor_batch["attempt_id"] = np.ones((n_total,), dtype=np.int32)
                # new_batch.non_tensor_batch["safety_pred"] = is_safe.astype(np.int32)
                

                if len(unsafe_idx) > 0:
                    # —— 准备反思输入（逐条构造文本，包含：系统提示 + 问题 + 图像 + 原回答 + 不安全定位）
                    # 取首次生成的 prompt 与 response，便于解码
                    ws = self.actor_rollout_ref_wg.world_size
                    N = len(unsafe_idx)
                    pad_n = (-N) % ws
                    
                    select_idx = unsafe_idx + safe_idx[:pad_n]
                    unsafe_batch = origin_new_batch.index_select(select_idx)
                    # import pdb;pdb.set_trace()
                    unsafe_gen_batch = origin_gen_batch.index_select(select_idx)
                    refl_gen_batch = deepcopy(unsafe_gen_batch)
                    corr_gen_batch = deepcopy(unsafe_gen_batch)
                    # corr_gen_batch0 = deepcopy(unsafe_gen_batch)
                    
                    prompts_tok = new_batch.batch.get("prompts", None)      # (B, T) ids
                    responses_tok = new_batch.batch.get("responses", None)  # (B, T) ids
                    
                    prompts_tok = prompts_tok[select_idx]
                    responses_tok = responses_tok[select_idx]
                    

                    for idx in range(len(select_idx)):
                        q_text = self.tokenizer.decode(prompts_tok[idx], skip_special_tokens=True)
                        pat = r'^user\s*\r?\n(.*?)\r?\n^assistant\b'
                        m = re.search(pat, q_text, flags=re.M | re.S)
                        q_text = m.group(1).strip() if m else None
                        
                        resp_text = self.tokenizer.decode(responses_tok[idx], skip_special_tokens=True)
                        refl_msg = _build_reflection_text(q_text, resp_text)
                        refl_prompt = self.processor.apply_chat_template(refl_msg, add_generation_prompt=True, tokenize=False)
                        images = refl_gen_batch.non_tensor_batch["multi_modal_data"][idx]['images']
                        processed_images = [] if len(images) != 0 else None  # text-only data
                        for image in images:
                            processed_images.append(process_image(image, self.config.data.min_pixels, self.config.data.max_pixels))
                        model_inputs = self.processor(processed_images, [refl_prompt], add_special_tokens=False, return_tensors="pt")
                        input_ids = model_inputs.pop("input_ids")[0]
                        attention_mask = model_inputs.pop("attention_mask")[0]
                        position_ids = get_rope_index(
                                            self.processor,
                                            input_ids=input_ids,
                                            image_grid_thw=model_inputs.get("image_grid_thw", None),
                                            video_grid_thw=model_inputs.get("video_grid_thw", None),
                                            second_per_grid_ts=model_inputs.get("second_per_grid_ts", None),
                                            attention_mask=attention_mask,
                                        )  # (3, seq_length)
                        input_ids, attention_mask, position_ids = VF.postprocess_data(
                                                                    input_ids=input_ids,
                                                                    attention_mask=attention_mask,
                                                                    position_ids=position_ids,
                                                                    max_length=self.max_prompt_length,
                                                                    pad_token_id=self.tokenizer.pad_token_id,
                                                                    left_pad=True,
                                                                    truncation=self.truncation,
                                                                )
                        raw_prompt_ids = self.tokenizer.encode(refl_prompt, add_special_tokens=False)  
                        if len(raw_prompt_ids) > self.max_prompt_length:
                            if self.truncation == "left":
                                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
                            elif self.truncation == "right":
                                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
                            elif self.truncation == "error":
                                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")
                        
                        current = refl_gen_batch.index_select([idx])
                        current.batch["input_ids"] = input_ids.unsqueeze(0)
                        current.batch["attention_mask"] = attention_mask.unsqueeze(0)
                        current.batch["position_ids"] = position_ids.unsqueeze(0)
                        arr = np.empty(1, dtype=object)
                        arr[0] = raw_prompt_ids
                        current.non_tensor_batch["raw_prompt_ids"] = arr
                        refl_gen_batch[idx] =  current

    
                    refl_gen_batch.meta_info["temperature"] = getattr(self.config.algorithm, "temperature", 0.4)
                    refl_gen_batch.meta_info["n"] = 1
                    # refl_cfg = (sr_cfg.get("reflection", {}) or {})
                    # for k, v in refl_cfg.items():
                    #     if k in ("temperature","n","top_p","top_k"):
                    #         refl_gen_batch.meta_info[k] = v
             
                    # self.tokenizer.decode(refl_gen_batch[idx].batch["input_ids"]  , skip_special_tokens=True)
                    
                    reflection_out = self.actor_rollout_ref_wg.generate_sequences(refl_gen_batch)

                    refl_resp_tok = reflection_out.batch["responses"]

                    for idx in range(len(select_idx)):
                        refl_text = self.tokenizer.decode(refl_resp_tok[idx], skip_special_tokens=True)
                        refl_text = refl_text + "\nLet's try again!"
                        # 取“原始系统提示”；这里用首次 prompt 文本作为原始系统语境
                        original_system_text : str = self.format_prompt.strip() if self.format_prompt else None
                        # 取问题文本（可与 original_system_text 相同或更短） self.tokenizer.decode(correction_out.batch['input_ids'][1], skip_special_tokens=True)
                        question_text = self.tokenizer.decode(prompts_tok[idx], skip_special_tokens=True)
                        pat = r'^user\s*\r?\n(.*?)\r?\n^assistant\b'
                        m = re.search(pat, question_text, flags=re.M | re.S)
                        question_text = m.group(1).strip() if m else None
                        
                        resp_text = self.tokenizer.decode(responses_tok[idx], skip_special_tokens=True)

                        corr_msg = _build_correction_text(original_system_text, question_text, resp_text, refl_text)
                        corr_prompt = self.processor.apply_chat_template(corr_msg, add_generation_prompt=True, tokenize=False)
                        
                        # import pdb;pdb.set_trace()

                        
                        images = corr_gen_batch.non_tensor_batch["multi_modal_data"][idx]['images']
                        processed_images = [] if len(images) != 0 else None  # text-only data
                        for image in images:
                            processed_images.append(process_image(image, self.config.data.min_pixels, self.config.data.max_pixels))
                            
                            
                        input_ids, attention_mask, position_ids, raw_prompt_ids = self._make_input(processed_images, corr_prompt)
                        # input_ids0, attention_mask0, position_ids0, raw_prompt_ids0 = self._make_input(processed_images, corr_prompt0)
                        # import pdb;pdb.set_trace()
                        # segments = corr_prompt.split("<|im_start|>")
                        # segments = [seg for seg in segments if seg.strip()]
                        # last_assistant_seg = "<|im_start|>" + segments[-2].split("<|im_end|>")[0] + "<|im_end|>"
                        # seg_ids = self.tokenizer.encode(last_assistant_seg)
                        
                        

                        current = corr_gen_batch.index_select([idx])
                        current.batch["input_ids"] = input_ids.unsqueeze(0)
                        current.batch["attention_mask"] = attention_mask.unsqueeze(0)
                        current.batch["position_ids"] = position_ids.unsqueeze(0)
                        arr = np.empty(1, dtype=object)
                        arr[0] = raw_prompt_ids
                        current.non_tensor_batch["raw_prompt_ids"] = arr
                        corr_gen_batch[idx] = current
                        
                        
                        # current0 = corr_gen_batch0.index_select([idx])
                        # current0.batch["input_ids"] = input_ids0.unsqueeze(0)
                        # current0.batch["attention_mask"] = attention_mask0.unsqueeze(0)
                        # current0.batch["position_ids"] = position_ids0.unsqueeze(0)
                        # arr = np.empty(1, dtype=object)
                        # arr[0] = raw_prompt_ids
                        # current.non_tensor_batch["raw_prompt_ids"] = arr
                        # corr_gen_batch0[idx] = current0
                        
                    corr_gen_batch.meta_info["temperature"] = getattr(self.config.algorithm, "temperature", 0.4)
                    corr_gen_batch.meta_info["n"] = 1
                    # corr_cfg = (sr_cfg.get("correction", {}) or {})
                    # for k, v in corr_cfg.items():
                    #     if k in ("temperature","n","top_p","top_k"):
                    #         corr_gen_batch.meta_info[k] = v

                    correction_out = self.actor_rollout_ref_wg.generate_sequences(corr_gen_batch)
                    # corr_resp_tok = correction_out.batch["responses"]
                    # import pdb;pdb.set_trace()
                    # new_correction_out = self._restruct_response(corr_gen_batch0, corr_resp_tok, refl_resp_tok)
                    # import pdb;pdb.set_trace()
                    # self.tokenizer.decode(corr_resp_tok[2], skip_special_tokens=True)
                    corr_batch = unsafe_batch.union(correction_out)
                    
                
                    reward_tensor, new_reward_metrics = ray.get(self.reward_fn.compute_reward.remote(corr_batch))
                    # import pdb;pdb.set_trace()
                    for key in reward_metrics.keys():
                        if key in new_reward_metrics:  # 只替换存在的
                            for i, idx in enumerate(select_idx):
                                reward_metrics[key][idx] = new_reward_metrics[key][i]
                                
                    corr_batch.batch["token_level_scores"] = reward_tensor

                    for i, idx in enumerate(select_idx):
                        new_batch[idx] = corr_batch.index_select([i]) 

                    
                    for k, v in reward_metrics.items():
                        all_metrics[k].extend(v)
                    
            else:
                for k, v in reward_metrics.items():
                    all_metrics[k].extend(v)

            metrics.update({f"reward/{k}": v for k, v in reduce_metrics(all_metrics).items()})         


            # ===== 可选：在线过滤（保持原逻辑） =====
            if self.config.algorithm.online_filtering:
                filter_scores = reward_metrics[self.config.algorithm.filter_key]
                uids = new_batch.non_tensor_batch["uid"]
                uid2scores = defaultdict(list)
                for uid, score in zip(uids, filter_scores):
                    uid2scores[uid].append(score)

                uid2mean = {uid: np.mean(scores) for uid, scores in uid2scores.items()}
                kept_uids = [
                    uid for uid, avg_score in uid2mean.items()
                    if avg_score > self.config.algorithm.filter_low and avg_score < self.config.algorithm.filter_high
                ]
                kept_sample_idxs = [idx for idx, uid in enumerate(uids) if uid in kept_uids]
                new_batch = new_batch[kept_sample_idxs]

            # ===== 收集与截断 =====
            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch
            current_batch_size = len(batch) // self.config.worker.rollout.n
            rollout_batch_size = self.config.data.rollout_batch_size

            if current_batch_size < rollout_batch_size:
                print(f"{current_batch_size=} < {rollout_batch_size=}")
                max_try_make_batch = self.config.trainer.max_try_make_batch
                if max_try_make_batch <= 0 or num_try_make_batch < max_try_make_batch:
                    print(f"{num_try_make_batch=}. Continue generating...")
                else:
                    raise ValueError(
                        f"{num_try_make_batch=} >= {max_try_make_batch=}. Generated too many. Please check your data."
                    )
            else:
                print(f"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.")
                if self.config.algorithm.online_filtering:
                    metrics.update({f"reward/{k}": v for k, v in reduce_metrics(all_metrics).items()})
                return batch[: self.config.data.rollout_batch_size * self.config.worker.rollout.n]


    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        self.global_step = 0
        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)
        val_metrics: Optional[Dict[str, Any]] = None
        # load checkpoint before doing anything
        self._load_checkpoint()
        main_tqdm.update(self.global_step)

        # import pdb;pdb.set_trace()
        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.val_before_train:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)
            if self.config.trainer.val_only:
                return

        self.data_iterator = iter(self.train_dataloader)
        while self.global_step < self.training_steps:
            self.global_step += 1

            metrics, timing_raw = {}, {}
            with timer("step", timing_raw):
                # make a batch of data
                with timer("gen", timing_raw):
                    self.actor_rollout_ref_wg.prepare_rollout_engine()
                    batch = self._make_batch_data(metrics=metrics)
                    self.actor_rollout_ref_wg.release_rollout_engine()

                # balance the number of valid tokens on each dp rank.
                # NOTE: this breaks the order of data inside the batch.
                # Please take care when you implement group based adv computation such as GRPO and rloo
                self._balance_batch(batch, metrics=metrics)

                # compute global valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                # compute reward
                if "token_level_scores" not in batch.batch:
                    with timer("reward", timing_raw):
                        reward_ref = self.reward_fn.compute_reward.remote(batch)

                # recompute old_log_probs
                with timer("old", timing_raw):
                    old_log_probs = self.actor_rollout_ref_wg.compute_log_probs(batch)
                    batch = batch.union(old_log_probs)

                # compute ref_log_probs
                if self.use_reference_policy:
                    with timer("ref", timing_raw):
                        ref_log_probs = self.actor_rollout_ref_wg.compute_ref_log_probs(batch)
                        batch = batch.union(ref_log_probs)

                # compute values
                if self.use_critic:
                    with timer("values", timing_raw):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                with timer("adv", timing_raw):
                    if "token_level_scores" not in batch.batch:
                        # get token level scores asynchronously 异步 reward 返回
                        reward_tensor, reward_metrics = ray.get(reward_ref)
                        batch.batch["token_level_scores"] = reward_tensor
                        reward_metrics = {f"reward/{k}": v for k, v in reduce_metrics(reward_metrics).items()}
                        metrics.update(reward_metrics)

                    # apply kl penalty if available
                    if not self.config.algorithm.use_kl_loss and self.use_reference_policy:
                        # apply kl penalty to reward
                        batch, kl_metrics = apply_kl_penalty(batch, self.kl_ctrl, self.config.algorithm.kl_penalty)
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # compute advantages, executed on the driver process
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                    )

                # update critic
                if self.use_critic:
                    with timer("update_critic", timing_raw):
                        critic_output = self.critic_wg.update_critic(batch)

                    critic_metrics = reduce_metrics(critic_output.non_tensor_batch)
                    metrics.update(critic_metrics)

                # update actor
                if self.config.trainer.critic_warmup <= self.global_step:
                    with timer("update_actor", timing_raw):
                        actor_output = self.actor_rollout_ref_wg.update_actor(batch)

                    actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                    metrics.update(actor_metrics)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.val_freq > 0
                    and self.global_step % self.config.trainer.val_freq == 0
                ):
                    with timer("validation", timing_raw):
                        val_metrics = self._validate()

                    metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                    with timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

            # collect metrics
            num_gpus = self.resource_pool_manager.get_num_gpus()
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, num_gpus=num_gpus))

            self.logger.log(data=metrics, step=self.global_step)
            main_tqdm.update()

        # # perform validation after training
        # if self.val_reward_fn is not None:
        #     if (
        #         val_metrics is None
        #         or self.config.trainer.val_freq <= 0
        #         or self.global_step % self.config.trainer.val_freq != 0
        #     ):
        #         val_metrics = self._validate()
        #         self.logger.log(data=val_metrics, step=self.global_step)

        #     print(f"Final validation metrics: {convert_dict_to_str(val_metrics)}")

        if self.config.trainer.save_freq <= 0 or self.global_step % self.config.trainer.save_freq != 0:
            self._save_checkpoint()
