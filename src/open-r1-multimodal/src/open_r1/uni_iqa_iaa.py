# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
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

import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset

from open_r1.trainer import Qwen2VLGRPOTrainerUni, GRPOConfig
from open_r1.task_rewards import (
    gaussian_score_reward,
    gaussian_width,
    is_valid_completion,
    local_group_ids,
    pairwise_rank_rewards,
    parse_rating_from_completion,
    reward_stride,
    task_enabled,
    task_kind,
)
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
import yaml
import json
import random
import math
import torch

# ----------------------- Fix the flash attention bug in the current version of transformers -----------------------
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionFlashAttention2,
    apply_rotary_pos_emb_flashatt,
    flash_attn_varlen_func,
)

def custom_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    if position_embeddings is None:
        # logger.warning_once(...)  # left as-is in upstream; logger may be undefined here
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos = emb.cos().float()
        sin = emb.sin().float()
    else:
        cos, sin = position_embeddings
        cos = cos.to(torch.float)
        sin = sin.to(torch.float)

    q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
    q = q.squeeze(0)
    k = k.squeeze(0)

    max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
    attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
        seq_length, -1
    )
    attn_output = self.proj(attn_output)
    return attn_output

Qwen2_5_VLVisionFlashAttention2.forward = custom_forward


# ----------------------- Main Script -----------------------
@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """
    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "rank", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the image"},
    )
    score_reward_threshold: Optional[float] = field(
        default=8.75,
        metadata={"help": "Tolerance margin tau_tol (1-100 scale) of the Gaussian score reward"},
    )
    gaussian_eta: Optional[float] = field(
        default=0.5,
        metadata={"help": "Minimum reward eta at an error of tau_tol (Eq. 8)"},
    )
    gaussian_c: Optional[float] = field(
        default=1.0,
        metadata={"help": "Scale c applied to the annotation dispersion in Eq. 8"},
    )
    rating_std_scale: Optional[float] = field(
        default=25.0,
        metadata={
            "help": "Converts the normalized KonIQ rating std (1-5 scale) to the 1-100 scale; "
            "100/(5-1)=25 by default"
        },
    )
    gaussian_floor_width: Optional[float] = field(
        default=None,
        metadata={
            "help": "Override the Gaussian tolerance floor omega_0 (e.g. 15.0 to match tau_a in "
            "the reward-scale control); by default it follows from tau_tol and eta"
        },
    )
    tau_a: Optional[float] = field(
        default=15.0,
        metadata={"help": "Bradley-Terry scale tau_a for the pairwise ranking reward (Eq. 9)"},
    )
    rank_eps_p: Optional[float] = field(
        default=1e-3,
        metadata={"help": "Probability clipping epsilon for the KL-based ranking reward"},
    )
    rank_weight_threshold: Optional[float] = field(
        default=1e-6,
        metadata={"help": "Partner weight threshold below which the ranking term is held constant"},
    )
    gaussian_tasks: Optional[str] = field(
        default="iqa",
        metadata={
            "help": "Tasks that receive the Gaussian score reward, comma separated "
            "(default 'iqa'; use 'iqa,iaa' for the Gaussian-only control)"
        },
    )
    rank_tasks: Optional[str] = field(
        default="iaa",
        metadata={
            "help": "Tasks that receive the pairwise ranking reward, comma separated "
            "(default 'iaa'; use 'iqa,iaa' or '' for the rank-only control)"
        },
    )
    dataset_iaa: Optional[str] = field(
        default=None,
        metadata={"help": "YAML file path for the IAA scoring dataset"},
    )
    dataset_iqa: Optional[str] = field(
        default=None,
        metadata={"help": "YAML file path for the IQA scoring dataset"},
    )

# Make script_args available to reward functions (trainer calls them without passing script_args)
_GLOBAL_SCRIPT_ARGS: Optional[GRPOScriptArguments] = None


# ----------------------- Prompts (UPDATED: <answer> outputs a single number) -----------------------
SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "The Assistant reasons inside <think>...</think> before answering "
    "(briefly for quality questions, in detail for aesthetic ones).\n"
    "The final answer MUST be provided inside <answer>...</answer>.\n"
    "Inside <answer>, output ONLY a single numeric rating (a float), with no extra text.\n"
    "The <think> field must appear before <answer>."
)

IQA_QUESTION_PROMPT = (
    "TASK: Image Quality Assessment (IQA).\n"
    "What is your overall rating on the quality of the given picture?\n"
    "The rating should be a float between 0 and 100, rounded to two decimal places, "
    "with 0 representing very poor quality and 100 representing excellent quality.\n"
    "Keep the reasoning brief and grounded in visible distortions.\n"
    "In <answer>, output ONLY the numeric score (e.g., 73.42)."
)

IAA_QUESTION_PROMPT = (
    "TASK: Image Aesthetic Assessment (IAA).\n"
    "What is your overall rating on the aesthetic quality of the given picture?\n"
    "The rating should be a float between 0 and 100, rounded to two decimal places, "
    "with 0 representing very poor aesthetics and 100 representing excellent aesthetics.\n"
    "Consider composition, lighting, color harmony, subject presentation, balance, style, and emotional impact.\n"
    "In <answer>, output ONLY the numeric score (e.g., 73.42)."
)


def gt_to_100(task: str, gt):
    """
    Map ground-truth scores to a unified 0-100 scale.
    - IQA: gt_score_norm might be in [0,1] or [1,5] (or already 0-100).
    - IAA: gt_score usually in [1,10] (or already 0-100).
    """
    if gt is None:
        return None
    try:
        x = float(gt)
    except Exception:
        return None

    if task == "iqa_score":
        if 0.0 <= x <= 1.0:
            return x * 100.0
        if 1.0 <= x <= 5.0:
            return (x - 1.0) / 4.0 * 100.0
        return max(0.0, min(100.0, x))
    elif task == "iaa_score":
        if 0.0 <= x <= 10.0:
            return x * 10.0
        return max(0.0, min(100.0, x))
    else:
        return max(0.0, min(100.0, x))


# ----------------------- Parsing (see open_r1.task_rewards) -----------------------
# parse_rating_from_completion / is_valid_completion live in open_r1.task_rewards
# so that the reward math and the format checks can be unit-tested without torch.


class LazySupervisedDataset(Dataset):
    def __init__(self, script_args: GRPOScriptArguments):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args

        self.iaa_samples = []
        self.iqa_samples = []
        if script_args.dataset_iaa:
            self.iaa_samples = self._load_samples_from_yaml(script_args.dataset_iaa)
        if script_args.dataset_iqa:
            self.iqa_samples = self._load_samples_from_yaml(script_args.dataset_iqa)

        if not self.iaa_samples and not self.iqa_samples:
            raise ValueError("At least one dataset file must be provided: --dataset_iaa or --dataset_iqa")

        self.total_len = len(self.iaa_samples) + len(self.iqa_samples)

    def _load_samples_from_yaml(self, data_path: str):
        samples = []
        if not data_path.endswith(".yaml"):
            raise ValueError(f"Unsupported file type: {data_path}")
        with open(data_path, "r") as file:
            yaml_data = yaml.safe_load(file)
            datasets = yaml_data.get("datasets", [])
            for data in datasets:
                json_path = data.get("json_path")
                sampling_strategy = data.get("sampling_strategy", "all")
                sampling_number = None

                if json_path.endswith(".jsonl"):
                    cur_data_dict = []
                    with open(json_path, "r") as json_file:
                        for line in json_file:
                            cur_data_dict.append(json.loads(line.strip()))
                elif json_path.endswith(".json"):
                    with open(json_path, "r") as json_file:
                        cur_data_dict = json.load(json_file)
                else:
                    raise ValueError(f"Unsupported file type: {json_path}")

                if ":" in sampling_strategy:
                    sampling_strategy, sampling_number = sampling_strategy.split(":")
                    if "%" in sampling_number:
                        sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                    else:
                        sampling_number = int(sampling_number)

                if sampling_strategy == "first" and sampling_number is not None:
                    cur_data_dict = cur_data_dict[:sampling_number]
                elif sampling_strategy == "end" and sampling_number is not None:
                    cur_data_dict = cur_data_dict[-sampling_number:]
                elif sampling_strategy == "random" and sampling_number is not None:
                    random.shuffle(cur_data_dict)
                    cur_data_dict = cur_data_dict[:sampling_number]

                print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                samples.extend(cur_data_dict)
        return samples

    def __len__(self):
        return self.total_len

    @property
    def task_sizes(self):
        """(n_iqa, n_iaa) for the task-interleaved sampler, or None."""
        if self.iqa_samples and self.iaa_samples:
            return (len(self.iqa_samples), len(self.iaa_samples))
        return None

    def __getitem__(self, index):
        if self.iqa_samples and self.iaa_samples:
            if index < len(self.iqa_samples):
                chosen_task = "iqa_score"
                example = self.iqa_samples[index]
                solution = example.get("gt_score_norm", None)
                prompt_text = IQA_QUESTION_PROMPT
            else:
                chosen_task = "iaa_score"
                index2 = index - len(self.iqa_samples)
                if index2 >= len(self.iaa_samples):
                    raise IndexError("Index out of range for iaa_samples")
                example = self.iaa_samples[index2]
                solution = example.get("gt_score", None)
                prompt_text = IAA_QUESTION_PROMPT
        elif self.iqa_samples:
            chosen_task = "iqa_score"
            example = self.iqa_samples[index]
            solution = example.get("gt_score_norm", None)
            prompt_text = IQA_QUESTION_PROMPT
        elif self.iaa_samples:
            chosen_task = "iaa_score"
            example = self.iaa_samples[index]
            solution = example.get("gt_score", None)
            prompt_text = IAA_QUESTION_PROMPT
        else:
            raise ValueError("No available dataset (iqa_samples or iaa_samples)")

        solution_100 = gt_to_100(chosen_task, solution)
        sample = {"task": chosen_task, "solution": solution_100}

        image = None
        image_root = self.script_args.image_root
        max_retry = 20

        def build_path(ex, task):
            rel = ex["image"]
            if os.path.isabs(rel):
                return rel
            if task == "iqa_score":
                return os.path.join(image_root, "Data-DeQA-Score", rel)
            else:
                return os.path.join(image_root, "ArtiMuse-10K-251219/images", rel)

        for _ in range(max_retry):
            try:
                image_path = build_path(example, chosen_task)
                with Image.open(image_path) as im:
                    im = im.convert("RGB")
                    image = im.copy()
                break
            except Exception:
                if chosen_task == "iqa_score":
                    example = self.iqa_samples[random.randint(0, len(self.iqa_samples) - 1)]
                    solution_100 = gt_to_100("iqa_score", example.get("gt_score_norm", None))
                else:
                    example = self.iaa_samples[random.randint(0, len(self.iaa_samples) - 1)]
                    solution_100 = gt_to_100("iaa_score", example.get("gt_score", None))

        if image is None:
            raise RuntimeError(f"Failed to load image after {max_retry} retries. Last path: {image_path}")

        # Standard deviation of the individual human ratings behind the mean
        # opinion score (KonIQ only), mapped to the same 1-100 scale as the
        # target.  It sets the width of the Gaussian score reward; ArtiMuse has
        # no such annotation, so the reward falls back to the tolerance floor.
        rating_std = None
        if chosen_task == "iqa_score":
            raw_std = example.get("std_norm", example.get("std"))
            if raw_std is not None:
                try:
                    rating_std = float(raw_std) * float(self.script_args.rating_std_scale)
                except (TypeError, ValueError):
                    rating_std = None

        sample["image"] = image
        sample["image_path"] = image_path
        sample["solution"] = solution_100
        sample["rating_std"] = rating_std

        sample["prompt"] = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]},
        ]
        return sample


# ----------------------- Rewards (UPDATED: numeric answer) -----------------------
def score_reward_old(completions, solution, task, image_path, **kwargs):
    """
    Unified reward for IQA & IAA on 0-100 scale:
      - Parse pred_100 from <answer> as a single numeric score
      - Reward = 1.0 if abs(pred_100 - gt_100) < threshold (default 10.0)
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []

    # The trainer may expand task/solution per generation; keep your original subsampling logic
    num_gen = len(task) // len(contents)
    subsampled_tasks = task[::num_gen]
    subsampled_solutions = solution[::num_gen]
    subsampled_image_paths = image_path[::num_gen]

    threshold = float((_GLOBAL_SCRIPT_ARGS.score_reward_threshold if _GLOBAL_SCRIPT_ARGS else 10.0))

    for i, (t, content, true_sol) in enumerate(zip(subsampled_tasks, contents, subsampled_solutions)):
        reward = 0.0
        pred = None
        try:
            pred = parse_rating_from_completion(content)
            if pred is not None and true_sol is not None:
                pred = max(0.0, min(100.0, float(pred)))
                gt = max(0.0, min(100.0, float(true_sol)))
                if abs(pred - gt) < threshold:
                    reward = 1.0
        except Exception as e:
            print("Error in computing reward", e)

        rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                current_rank = torch.distributed.get_rank()
            else:
                current_rank = 0
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"------------- {current_time} Rank: {current_rank} Task: {t} Reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Image Path: {subsampled_image_paths[i]}\n")
                if pred is not None:
                    f.write(f"Model Score(0-100): {pred}\n")
                f.write(f"Ground Truth(0-100): {true_sol}\n")

    return rewards


# ----------------------- Rewards (paper Eq. 8-10) -----------------------
def _dist_all_gather(obj):
    """Concatenate ``obj`` from every data-parallel process.

    Ranking partners are the other images in the generation batch, which spans
    all processes: the trainer gives each process one prompt with G
    completions.  Falls back to the local list when training single-process.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world = torch.distributed.get_world_size()
        parts = [None for _ in range(world)]
        torch.distributed.all_gather_object(parts, obj)
        merged = []
        for part in parts:
            merged.extend(part)
        return merged
    return list(obj)


def score_reward(completions, solution, task, image_path, rating_std=None, **kwargs):
    """Gaussian score reward, Eq. (8).

    The width is set by the dispersion of the human ratings behind the target
    (``rating_std``), never by the prediction error.  Tasks not listed in
    ``--gaussian_tasks`` receive 0 here; by default aesthetics are scored by
    the pairwise ranking reward instead.
    """
    contents = [c[0]["content"] for c in completions]
    n = len(contents)
    rewards = [0.0] * n
    if n == 0:
        return rewards

    args = _GLOBAL_SCRIPT_ARGS
    tau_tol = float(args.score_reward_threshold if args is not None else 8.75)
    eta = float(args.gaussian_eta if args is not None else 0.5)
    c_disp = float(args.gaussian_c if args is not None else 1.0)
    floor_override = args.gaussian_floor_width if args is not None else None
    gaussian_tasks = args.gaussian_tasks if args is not None else "iqa"

    tasks = reward_stride(task, n)
    gts = reward_stride(solution, n)
    stds = reward_stride(rating_std, n) if rating_std is not None else [None] * n

    for i, (content, t, gt, std) in enumerate(zip(contents, tasks, gts, stds)):
        if not task_enabled(gaussian_tasks, t):
            continue
        if not is_valid_completion(content):
            continue
        pred = parse_rating_from_completion(content)
        if pred is None or gt is None:
            continue
        pred = max(0.0, min(100.0, float(pred)))
        gt = max(0.0, min(100.0, float(gt)))
        width = gaussian_width(
            std,
            tau_tol=tau_tol,
            eta=eta,
            c=c_disp,
            floor_override=floor_override,
        )
        rewards[i] = float(gaussian_score_reward(pred, gt, width))

    return rewards


# ----------------------- Pairwise ranking reward (Eq. 9) -----------------------
def rank_reward(completions, solution, task, image_path, **kwargs):
    """KL-based pairwise ranking reward over in-batch images of the same task.

    For each completion of image i and each partner image j in the generation
    batch, the reward compares the predicted gap to j's mean valid score with
    the Bradley-Terry target, and averages the Bernoulli KL divergences with
    pair weights ``w_ij = |2 p_gt^ij - 1|``.  Near-ties therefore receive less
    weight, as in the paper (the previous implementation did the opposite).
    """
    contents = [c[0]["content"] for c in completions]
    n = len(contents)
    rewards = [0.0] * n
    if n == 0:
        return rewards

    args = _GLOBAL_SCRIPT_ARGS
    tau_a = float(args.tau_a if args is not None else 15.0)
    eps_p = float(args.rank_eps_p if args is not None else 1e-3)
    weight_threshold = float(args.rank_weight_threshold if args is not None else 1e-6)
    rank_tasks = args.rank_tasks if args is not None else "iaa"

    stride = max(1, len(task) // n)
    tasks = reward_stride(task, n)
    gts = reward_stride(solution, n)
    paths = reward_stride(image_path, n)

    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()

    local_gids = local_group_ids(tasks, gts, paths, stride)
    records = []
    for i in range(n):
        pred = parse_rating_from_completion(contents[i]) if is_valid_completion(contents[i]) else None
        if pred is not None:
            pred = float(pred)
            if not math.isfinite(pred) or not (0.0 <= pred <= 100.0):
                pred = None
        kind = task_kind(tasks[i])
        enabled = kind is not None and task_enabled(rank_tasks, tasks[i])
        gid = None
        if enabled and pred is not None and gts[i] is not None:
            gid = (kind, rank, local_gids[i])
        records.append(
            {
                "origin": rank,
                "local_idx": i,
                "gid": gid,
                "gt": None if gts[i] is None else float(gts[i]),
                "pred": pred,
            }
        )

    # Partner construction uses the whole generation batch, independent of how
    # it is sharded across processes.
    gathered = _dist_all_gather(records)
    global_rewards = [0.0] * len(gathered)

    gids_by_kind = []
    for rec in gathered:
        gid = rec["gid"]
        if gid is not None and gid[0] not in gids_by_kind:
            gids_by_kind.append(gid[0])

    for kind in gids_by_kind:
        seen = []
        for rec in gathered:
            gid = rec["gid"]
            if gid is None or gid[0] != kind:
                continue
            if gid not in seen:
                seen.append(gid)
        if not seen:
            continue

        slot_map = {gid: [] for gid in seen}
        groups = {gid: {"gt": None, "preds": []} for gid in seen}
        for idx, rec in enumerate(gathered):
            gid = rec["gid"]
            if gid is None or gid[0] != kind:
                continue
            slot_map[gid].append(idx)
            groups[gid]["preds"].append(rec["pred"])
            if groups[gid]["gt"] is None and rec["gt"] is not None:
                groups[gid]["gt"] = rec["gt"]

        valid_keys = [gid for gid in seen if groups[gid]["gt"] is not None]
        if not valid_keys:
            continue
        valid_groups = [groups[gid] for gid in valid_keys]
        group_rewards = pairwise_rank_rewards(
            valid_groups,
            tau_a=tau_a,
            eps_p=eps_p,
            weight_threshold=weight_threshold,
        )
        for pos, gid in enumerate(valid_keys):
            for slot, rec_idx in enumerate(slot_map[gid]):
                global_rewards[rec_idx] = group_rewards[pos][slot]

    for rec_idx, rec in enumerate(gathered):
        if rec["origin"] == rank:
            rewards[rec["local_idx"]] = float(global_rewards[rec_idx])

    return rewards

# ----------------------- NEW: IAA completion-level rank reward -----------------------
def rank_reward_thurstone(completions, solution, task, image_path, **kwargs):
    """
    Completion-level IAA rank reward.

    思想：
    1) 对同一样本的多个 completion，先估计 sample-level mean / variance
    2) 对于样本 x_i 的第 k 个 completion 分数 q_k(x_i)，
       用它去和其他样本的 mean score 比较，而不是复制一个 sample-level 常数 reward
    3) GT 偏好使用 soft preference:
           p_gt(i>j) = sigmoid((gt_i - gt_j) / tau)
    4) Pred 偏好使用 Thurstone-style:
           p_pred_k(i>j) = sigmoid((q_k(x_i) - mu_j) / sqrt(var_i + var_j + eps))
    5) Pair loss = BCE(p_gt, p_pred_k)
    6) 难对（gt差小）权重大:
           w_ij = exp(-|gt_i - gt_j| / m)
    7) 最终 reward 是 completion-level：
           r_k(i) = 1 - weighted_mean_BCE / max_bce

    只对 IAA 样本生效；IQA completion 返回 0.
    """

    contents = [c[0]["content"] for c in completions]
    rewards = [0.0 for _ in contents]

    # --------------------------------------------------
    # 1) 先对 metadata 做对齐
    # --------------------------------------------------
    if len(task) == len(contents):
        tasks = list(task)
        gts = list(solution)
        paths = list(image_path)
    else:
        num_gen = len(task) // len(contents)
        tasks = task[::num_gen]
        gts = solution[::num_gen]
        paths = image_path[::num_gen]

    # --------------------------------------------------
    # 2) 解析每个 completion 的预测分数，归一化到 [0,1]
    # --------------------------------------------------
    preds = []
    for content in contents:
        p = parse_rating_from_completion(content)
        preds.append(None if p is None else max(0.0, min(1.0, float(p) / 100.0)))

    # --------------------------------------------------
    # 3) 根据连续相同的 (task, gt, image_path) 把 completion 分成 sample group
    #    假设同一样本的多个 completion 是相邻排列的（GRPO 通常如此）
    # --------------------------------------------------
    group_ids = []
    group_keys = []
    current_gid = -1
    prev_key = None

    for t, gt, pth in zip(tasks, gts, paths):
        key = (str(t), float(gt) if gt is not None else None, str(pth))
        if key != prev_key:
            current_gid += 1
            group_keys.append(key)
            prev_key = key
        group_ids.append(current_gid)

    num_groups = current_gid + 1

    # --------------------------------------------------
    # 4) 统计每个 sample group 的 mean / variance
    # --------------------------------------------------
    group_means = [None for _ in range(num_groups)]
    group_vars  = [None for _ in range(num_groups)]
    group_tasks = [None for _ in range(num_groups)]
    group_gts   = [None for _ in range(num_groups)]

    for gid in range(num_groups):
        idxs = [i for i, g in enumerate(group_ids) if g == gid]
        vals = [preds[i] for i in idxs if preds[i] is not None]

        group_tasks[gid] = tasks[idxs[0]]
        group_gts[gid] = gts[idxs[0]]

        if len(vals) == 0:
            group_means[gid] = None
            group_vars[gid] = None
        else:
            mu = sum(vals) / len(vals)
            var = sum((x - mu) ** 2 for x in vals) / len(vals)
            group_means[gid] = mu
            group_vars[gid] = var

    # --------------------------------------------------
    # 5) 只收集 IAA group
    # --------------------------------------------------
    iaa_groups = []
    for gid in range(num_groups):
        task_name = str(group_tasks[gid]).lower()
        if ("iaa" in task_name) and (group_means[gid] is not None) and (group_gts[gid] is not None):
            iaa_groups.append(gid)

    if len(iaa_groups) < 2:
        return rewards

    # --------------------------------------------------
    # 6) 超参
    # --------------------------------------------------
    tau = 0.08      # soft preference 温度（GT差值 -> 概率）
    m = 0.12        # hard-pair 权重温度
    eps = 1e-6
    rank_scale = 1.0

    def sigmoid(x):
        return 1.0 / (1.0 + math.exp(-x))

    def bce(p, q):
        q = min(1.0 - eps, max(eps, q))
        return -(p * math.log(q) + (1.0 - p) * math.log(1.0 - q))

    max_bce = -math.log(eps)

    # --------------------------------------------------
    # 7) 对每个 completion 单独计算 reward
    # --------------------------------------------------
    for idx in range(len(contents)):
        gid_i = group_ids[idx]

        # 只对 IAA completion 做 rank reward
        if gid_i not in iaa_groups:
            continue

        q_i = preds[idx]
        if q_i is None:
            rewards[idx] = 0.0
            continue

        gt_i = float(group_gts[gid_i]) / 100.0
        var_i = group_vars[gid_i]

        loss_sum = 0.0
        w_sum = 0.0

        for gid_j in iaa_groups:
            if gid_j == gid_i:
                continue

            gt_j = float(group_gts[gid_j]) / 100.0
            mu_j = group_means[gid_j]
            var_j = group_vars[gid_j]

            # GT soft preference
            p_gt = sigmoid((gt_i - gt_j) / tau)

            # completion-level Thurstone-style predicted preference
            denom = math.sqrt(var_i + var_j + eps)
            p_pred = sigmoid((q_i - mu_j) / denom)

            # hard-pair weighting: gt差越小，权重越大
            w = math.exp(-abs(gt_i - gt_j) / m)

            loss_sum += w * bce(p_gt, p_pred)
            w_sum += w

        mean_loss = loss_sum / w_sum
        r = 1.0 - (mean_loss / max_bce)
        r = max(0.0, min(1.0, r * rank_scale))

        rewards[idx] = float(r)

    return rewards


def format_reward(completions, **kwargs):
    """Shared format reward R_fmt in {0, 1}.

    Equals 1 only when the completion contains exactly one <answer> field with
    a single parsable in-range score.  <think> is optional, but when present it
    must occur exactly once and before the answer.
    """
    rewards = []

    for completion in completions:
        content = completion[0]["content"]
        try:
            reward = 1.0 if is_valid_completion(content) else 0.0
        except Exception:
            reward = 0.0
        rewards.append(reward)
    return rewards


reward_funcs_registry = {
    "accuracy": score_reward,
    "rank": rank_reward,
    "format": format_reward,
}


def main(script_args, training_args, model_args):
    global _GLOBAL_SCRIPT_ARGS
    _GLOBAL_SCRIPT_ARGS = script_args  # make reward hyperparameters available to reward funcs

    print(
        "reward forms: Gaussian for "
        f"[{script_args.gaussian_tasks}], ranking for [{script_args.rank_tasks}]"
    )
    overlap = [
        kind
        for kind in ("iqa", "iaa")
        if task_enabled(script_args.gaussian_tasks, kind)
        and task_enabled(script_args.rank_tasks, kind)
    ]
    if overlap:
        print(
            "[WARN] Both reward forms are enabled for: "
            f"{', '.join(overlap)}. TATAR assigns exactly one scoring reward per task."
        )

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print("reward_funcs:", reward_funcs)

    dataset = LazySupervisedDataset(script_args)

    trainer_cls = Qwen2VLGRPOTrainerUni
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        torch_dtype=model_args.torch_dtype,
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)