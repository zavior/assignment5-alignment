import torch, time, argparse, os
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment import drgrpo_grader
from cs336_alignment.vllm_utils_single_gpu import VLLMServer
from transformers import PreTrainedTokenizer, PreTrainedModel
from torch.nn.utils.rnn import pad_sequence
from typing import Callable, Literal
import swanlab, logging, json, gc
import numpy as np
from bitsandbytes.optim import AdamW8bit
from pathlib import Path
import torch.nn.functional as F

logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    # 两次批量分词（Rust 端并行），不建 tensor，直接拿 list[list[int]]
    prompt_ids = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    output_ids = tokenizer(output_strs, add_special_tokens=False)["input_ids"]

    seqs = [torch.tensor(p + o, dtype=torch.long) for p, o in zip(prompt_ids, output_ids)]
    prompt_lens = torch.tensor([len(p) for p in prompt_ids])
    seq_lens = torch.tensor([len(s) for s in seqs])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    full = pad_sequence(seqs, batch_first=True, padding_value=pad_id)  # (B, L_max)

    input_ids = full[:, :-1]
    labels = full[:, 1:]

    # labels[:, j] 对应 full 的位置 j+1；response 在 full 中占 [P, L)
    pos = torch.arange(1, full.size(1)).unsqueeze(0)          # (1, L_max-1)
    response_mask = (pos >= prompt_lens[:, None]) & (pos < seq_lens[:, None])

    return {"input_ids": input_ids, "labels": labels, "response_mask": response_mask}

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False, ) -> dict[str, torch.Tensor]:

    logits = model(input_ids).logits  # B, L, V

    # log_softprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)  # B, L, V
    # log_probs = log_softprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    # cross_entropy 内部做 fp32 log_softmax，比显式 materialize (B,L,V) 的 log_softmax 省一份显存
    log_probs = -F.cross_entropy(
                    logits.view(-1, logits.size(-1)),      # 不要 .float()
                    labels.reshape(-1),
                    reduction="none",
                ).view(labels.shape)

    out =  {"log_probs" : log_probs}

    if return_token_entropy:
        # 这条路要 materialize (B, L, V) 的 fp32 log_softmax，显存开销大，只在 debug 时开
        token_logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        out["token_entropy"] = -(token_logprobs.exp() * token_logprobs).sum(-1)
    
    return out

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    assert len(rollout_responses) == len(repeated_ground_truths)

    scores = [reward_fn(r, gt) for r, gt in zip(rollout_responses, repeated_ground_truths)]
    rewards = torch.tensor([s["reward"] for s in scores], dtype=torch.float32)  # (N,)

    #calculate mean length of responses distinguish by reward
    response_lengths = [len(r) for r in rollout_responses]
    reward_to_length = {}
    for i, s in enumerate(scores):
        reward = s["reward"]
        reward_to_length.setdefault(reward, []).append(response_lengths[i])

    with torch.no_grad():
        metadata = {
            f"{reward_name}_mean": sum(s[reward_name] for s in scores) / len(scores)
            for reward_name in scores[0]          # 通常是 reward / format_reward / answer_reward
        }
        # Add mean lengths for each reward category
        for reward, lengths in reward_to_length.items():
            metadata[f"reward{reward}_length_mean"] = sum(lengths) / len(lengths)

    return rewards, metadata

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    # rollout_batch_size = n_prompts_per_rollout_batch * group_size
    reward = raw_rewards.detach().float()

    assert reward.numel() % group_size == 0, (
        f"{reward.numel()} rewards not divisible by group_size={group_size}"
    )
    n_prompts_per_rollout_batch = reward.numel() // group_size
    group_reward = reward.reshape(n_prompts_per_rollout_batch, group_size)
    
    corr = 1 if group_size > 1 else 0
    group_reward_mean = group_reward.mean(dim = -1, keepdim = True)
    group_reward_std = group_reward.std(dim = -1, keepdim = True, correction=corr)

    if baseline == "mean":
        out = group_reward - group_reward_mean
    elif baseline == "none":
        out = group_reward
    else:
        raise NotImplementedError
    
    if advantage_normalizer == "std":
        out = out / (group_reward_std + advantage_eps)
    elif advantage_normalizer == "none":
        pass
    elif advantage_normalizer == "mean":
        out = out / (group_reward_mean + advantage_eps)
    else:
        raise NotImplementedError

    with torch.no_grad():
        metadata = {
                "reward/mean" : reward.mean().item(),
                # "reward/std" :  reward.std(),
                # "reward/min" : reward.min(),
                # "reward/max" : reward.max(),
                # "group/mean" : group_reward_mean.mean(),
                "group/std" : group_reward_std.mean().item(),
                "group/std_zero_frac" : (group_reward_std < 1e-8).float().mean().item(),
                "group/all_zero_frac" : (group_reward == 0).all(dim=-1).float().mean().item(),
                "group/all_one_frac" : (group_reward == 1).all(dim=-1).float().mean().item(),
                "group/any_zero_frac" : (group_reward == 0).any(dim=-1).float().mean().item(),
                "group/any_one_frac" : (group_reward == 1).any(dim=-1).float().mean().item()
            }

    return (out.view(reward.numel()),
            metadata)

def compute_policy_gradient_loss(     
    raw_rewards_or_advantages: torch.Tensor,     
    policy_log_probs: torch.Tensor,     
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",     
    old_log_probs: torch.Tensor | None = None,     
    cliprange: float | None = None,     
    response_mask: torch.Tensor | None = None, ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    # print(raw_rewards_or_advantages.shape, policy_log_probs.shape, old_log_probs.shape if old_log_probs is not None else None)
    # print((policy_log_probs - old_log_probs).abs().max().item())

    raw_rewards_or_advantages = raw_rewards_or_advantages.reshape(-1, 1)

    advantage = raw_rewards_or_advantages

    if importance_reweighting_method == "none":
        loss = - advantage * policy_log_probs
        return (loss, {})

    if importance_reweighting_method == "noclip":
        if old_log_probs is None:
            raise ValueError("old_log_probs is required when importance_reweighting_method='noclip'")
        old_log_probs = old_log_probs.detach()
        ratio = torch.exp(policy_log_probs - old_log_probs)
        loss = - ratio * advantage
        with torch.no_grad():
            metadata = {
                "ratio_mean": ratio.mean().item(),
                "ratio_std": ratio.std().item(),
            }
        return (loss, metadata)

    if importance_reweighting_method == "grpo":
        if cliprange is None or old_log_probs is None:
            raise ValueError("cliprange and old_log_probs are required when importance_reweighting_method='grpo'")
        old_log_probs = old_log_probs.detach()
        ratio = torch.exp(policy_log_probs - old_log_probs)
        clip = torch.clamp(ratio, min = 1.0 - cliprange, max = 1.0 + cliprange)
        loss = -torch.min(ratio * advantage, clip * advantage)
        with torch.no_grad():
            gradient_cut = ((ratio * advantage) > (clip * advantage))
            metadata = {
                "ratio_mean":     ratio.mean(),
                "ratio_std":      ratio.std(),
                "clip_frac":      gradient_cut.float().mean(),   # 真正被切掉梯度的比例
                "clip_frac_high": (ratio > 1.0 + cliprange).float().mean(),
                "clip_frac_low":  (ratio < 1.0 - cliprange).float().mean(),
        }
        return (loss, metadata)

    if importance_reweighting_method == "gspo":
        if cliprange is None or old_log_probs is None or response_mask is None:
            raise ValueError("cliprange, old_log_probs, and response_mask are required when importance_reweighting_method='gspo'")
        ratio = policy_log_probs - old_log_probs.detach()
        ratio = torch.masked_fill(ratio, ~response_mask.bool(), 0.0)
        len_seq = response_mask.bool().sum(dim=-1, keepdim=True).clamp(min=1)
        ratio_per_seq = torch.exp(ratio.float().sum(dim=-1, keepdim=True) / len_seq)
        clip = torch.clamp(ratio_per_seq, min = 1.0 - cliprange, max = 1.0 + cliprange)
        loss = -torch.min(ratio_per_seq * advantage, clip * advantage)
        loss = loss.expand(loss.size(0), response_mask.size(1))
        with torch.no_grad():
            gradient_cut = ((ratio_per_seq * advantage) > (clip * advantage))
            metadata = {
                "ratio_mean":     ratio_per_seq.mean(),
                "ratio_std":      ratio_per_seq.std(),
                "clip_frac":      gradient_cut.float().mean(),   # 真正被切掉梯度的比例
                "clip_frac_high": (ratio_per_seq > 1.0 + cliprange).float().mean(),
                "clip_frac_low":  (ratio_per_seq < 1.0 - cliprange).float().mean(),
        }
        return (loss, metadata)

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    pt = per_token_policy_gradient_loss
    masked = torch.where(mask.bool(), pt, torch.zeros_like(pt))
    # print("Masked Loss:", masked)
    if loss_normalization == "sequence":
        n = mask.to(pt.dtype).sum(dim=-1).clamp(min=1)     # ① 防 0/0
        # print("Number of Tokens per Sequence:", n)
        tmp = masked.sum(dim=-1) / n
        # print("Loss per Sequence:", tmp)
        # print("Mean Loss across Sequences:", tmp.mean())
        return (masked.sum(dim=-1) / n).mean()

    if loss_normalization == "constant":                      # ② 分支还是空的
        if normalization_constant is None:
            raise ValueError("normalization_constant is required when loss_normalization='constant'")
        return masked.sum() / normalization_constant

    raise NotImplementedError(f"unknown loss_normalization: {loss_normalization}")   # ③

def update_metadata_acc(key_prefix: str, metadata_acc: dict[str, float], metadata: dict[str, float], step: int, total: int) -> None:
    """按 step/total 加权累加到 metadata_acc。

    key_prefix 为空串时不加前缀（compute_group_normalized_rewards 的 key 自带 reward/ group/ 命名空间，
    再套一层会变成三级前缀）。tensor 在这里统一落成 python 标量：grpo / gspo 分支返回的是
    CUDA tensor，直接丢给 swanlab.log 既占显存也不一定能序列化。
    """
    for k, v in metadata.items():
        key = f"{key_prefix}/{k}" if key_prefix else k
        if isinstance(v, torch.Tensor):
            v = v.item()
        metadata_acc[key] = v * step / total + metadata_acc.get(key, 0.0)

def grpo_train_step(     
    model: PreTrainedModel,     
    tokenizer: PreTrainedTokenizer,     
    optimizer: torch.optim.Optimizer,     
    gradient_accumulation_steps: int,     
    max_grad_norm: float | None,     
    reward_fn: Callable[[str, str], dict[str, float]],     
    repeated_prompts: list[str],     
    rollout_responses: list[str],     
    repeated_ground_truths: list[str],     
    group_size: int,     
    # Reward normalization     
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,     
    advantage_normalizer: Literal["std", "none", "mean"] = "std",    
    # Importance reweighting and clipping     
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",     
    old_log_probs: torch.Tensor | None = None,     
    cliprange: float | None = None,     
    # Loss normalization     
    loss_normalization: Literal["sequence", "constant"] = "sequence",     
    normalization_constant: int | None = None, 
    run_pytest: bool = False) -> tuple[torch.Tensor, dict[str, float]]:
    # run_pytest 现在不再有作用（函数内已不调 swanlab），保留参数只为不破坏 pytest adapter 的调用签名。
    # print(f"group_size: {group_size}, baseline: {baseline}, advantage_eps: {advantage_eps}, advantage_normalizer: {advantage_normalizer}, loss_normalization: {loss_normalization}, gradient_accumulation_steps: {gradient_accumulation_steps}, max_grad_norm: {max_grad_norm}")
    step_start_ts = time.time()

    batch_size = len(repeated_prompts)
    assert batch_size % gradient_accumulation_steps == 0, "The number of prompts must be divisible by the gradient accumulation steps."
    microbatch_size = batch_size // gradient_accumulation_steps 

    # print(group_size, len(repeated_prompts), len(rollout_responses), len(repeated_ground_truths))

    # rollout_batch_size = n_prompts_per_rollout_batch * group_size
    metadata_acc = {}

    raw_rewards, metadata = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    update_metadata_acc("rollout", metadata_acc, metadata, 1, 1)
    # logging.debug(f"Raw Rewards: {raw_rewards.shape[0]}")

    group_normalized_rewards, metadata = compute_group_normalized_rewards(raw_rewards, 
                                                        group_size, 
                                                        baseline=baseline, 
                                                        advantage_eps=advantage_eps, 
                                                        advantage_normalizer=advantage_normalizer)
    update_metadata_acc("", metadata_acc, metadata, 1, 1)   # key 自带 reward/ group/ 命名空间
    # logging.debug(f"Group Normalized Rewards: {group_normalized_rewards.shape[0]}")

    # 如果以后加了 KL 正则项或 entropy bonus，那部分梯度不依赖 advantage，"过滤是无损的"这个前提就不成立了，到时候过滤逻辑要跟着改。
    # remove all zero group from group_normalized_rewards
    group_normalized_rewards = group_normalized_rewards.to(model.device)
    all_zero_group = (group_normalized_rewards.view(-1, group_size) == 0).all(dim=-1).to(model.device)
    if all_zero_group.any():
        group_normalized_rewards = group_normalized_rewards.view(-1, group_size)[~all_zero_group].view(-1)
        if old_log_probs is not None:
            T = old_log_probs.shape[-1]
            old_log_probs = old_log_probs.reshape(-1, group_size, T)[~all_zero_group].reshape(-1, T)
        # remove all zero groups from the input data as well
        repeated_prompts = [p for i, p in enumerate(repeated_prompts) if not all_zero_group[i // group_size]]
        rollout_responses = [r for i, r in enumerate(rollout_responses) if not all_zero_group[i // group_size]]
        repeated_ground_truths = [g for i, g in enumerate(repeated_ground_truths) if not all_zero_group[i // group_size]]
        
    loss_acc = torch.tensor(0.0, device=model.device)
    actual_batch_size = len(repeated_prompts)
    metadata_acc["train/kept_frac"] = actual_batch_size / batch_size
    if actual_batch_size == 0:
        # 整个 train batch 的组全被过滤掉了：没有梯度可用，直接跳过这一步
        metadata_acc["train/skipped"] = 1.0
        metadata_acc["train/step_time"] = time.time() - step_start_ts
        logging.warning("All groups had zero advantage, skipping this train step.")
        return (loss_acc, metadata_acc)
    metadata_acc["train/skipped"] = 0.0

    # {"input_ids": input_ids, "labels": labels, "response_mask": response_mask}
    data = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids, labels, response_mask = data["input_ids"], data["labels"], data["response_mask"]

    if old_log_probs is not None:
        assert old_log_probs.shape[-1] >= response_mask.shape[-1], (old_log_probs.shape, response_mask.shape)
        old_log_probs = old_log_probs[:, :response_mask.shape[-1]]

    input_ids = input_ids.to(model.device)
    labels = labels.to(model.device)
    response_mask = response_mask.to(model.device)

    optimizer.zero_grad()
    nll_sum  = torch.tensor(0.0, device=model.device)
    tok_sum  = torch.tensor(0,   device=model.device)

    metadata_acc["train/step_prep_time"] = time.time() - step_start_ts
    step_train_start_ts = time.time()

    for i in range(0, actual_batch_size, microbatch_size):
        microbatch_start_ts = time.time()

        if i + microbatch_size > actual_batch_size:
            sl = slice(i, actual_batch_size)
            gradient_acc_step = actual_batch_size - i
        else:
            sl = slice(i, i + microbatch_size)
            gradient_acc_step = microbatch_size

        # inputs_microbatch, rollout_microbatch, truth_microbatch = repeated_prompts[sl], rollout_responses[sl], repeated_ground_truths[sl]
        input_ids_microbatch, labels_microbatch, response_mask_microbatch = input_ids[sl], labels[sl], response_mask[sl]
        
        data_microbatch = get_response_log_probs(model, input_ids_microbatch, labels_microbatch, return_token_entropy=False)
        # logging.debug(f"Log Probs: mean={data_microbatch['log_probs'].mean():.4f}, std={data_microbatch['log_probs'].std():.4f}")

        old_log_probs_microbatch = None if old_log_probs is None else old_log_probs[sl].to(model.device)
        group_normalized_rewards_microbatch = group_normalized_rewards[sl].to(model.device)
        policy_log_probs_microbatch = data_microbatch["log_probs"].to(model.device)

        with torch.no_grad():
            m = response_mask_microbatch.bool()
            nll_sum += -(policy_log_probs_microbatch[m]).sum()
            tok_sum += m.sum()

        loss, metadata = compute_policy_gradient_loss(
            group_normalized_rewards_microbatch, 
            policy_log_probs=policy_log_probs_microbatch, 
            importance_reweighting_method=importance_reweighting_method, 
            old_log_probs=old_log_probs_microbatch, 
            cliprange=cliprange, 
            response_mask=response_mask_microbatch
        )
        update_metadata_acc("train", metadata_acc, metadata, gradient_acc_step, actual_batch_size)
        # logging.debug(f"Policy Gradient Loss: mean={loss.mean():.4f}, std={loss.std():.4f}")

        loss = aggregate_loss_across_microbatch(
            loss, 
            mask=response_mask_microbatch, 
            loss_normalization=loss_normalization, 
            normalization_constant=normalization_constant
        )
        # logging.debug(f"Aggregated Loss: mean={loss.mean():.4f}, std={loss.std():.4f}")

        if loss_normalization == "sequence":
            loss = loss * gradient_acc_step / actual_batch_size
        loss_acc += loss.detach() 
        loss.backward()

        # swanlab.log({"perf/microbatch_time": time.time() - microbatch_start_ts})

    if max_grad_norm is not None:
        # clip_grad_norm_ 返回的是裁剪【前】的范数，正是想记录的那个
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        metadata_acc["train/grad_norm"] = grad_norm.item()
    optimizer.step()
    optimizer.zero_grad()

    metadata_acc["train/nll_token_mean"] = (nll_sum / tok_sum).item()   # token 级平均 NLL，不是熵
    metadata_acc["train/step_train_time"] = time.time() - step_train_start_ts
    metadata_acc["train/step_time"] = time.time() - step_start_ts
    logging.debug(f"Metadata Accumulated: {metadata_acc}")

    return (loss_acc, metadata_acc)

def save_resumable(model, optimizer, rollout_step, path="checkpoints/latest"):
    """滚动覆盖的续跑点，只保留一份。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(p / "model")
    torch.save({"rollout_step": rollout_step, "optimizer": optimizer.state_dict()},
               p / "trainer_state.pt")

def load_resumable(optimizer, path="checkpoints/latest"):
    """返回已完成的 rollout_step 数；模型权重用 from_pretrained(path/'model') 加载。"""
    # weights_only 在 torch 2.6+ 默认 True，优化器 state_dict 里有非张量对象，
    # 报错就把这个参数显式设为 False。
    state = torch.load(Path(path) / "trainer_state.pt", map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    return state["rollout_step"]

def save_checkpoint_and_evaluate(
    model: PreTrainedModel,
    optimizer: torch.optim.Optimizer, 
    seed: int, 
    rollout_step: int,
    server: VLLMServer,
    val_prompts: list[str],
    val_answers: list[str],
    reward_fn: Callable[[str, str], dict[str, float]],
    sampling_max_tokens: int,
    global_step: int,
    axis: dict[str, int],
):
    eval_start_ts = time.time()
    logging.info(f"Saving model checkpoint at rollout_step {rollout_step}...")
    # save_resumable(model, optimizer, rollout_step, path=f"checkpoints/grpo_step_{rollout_step}")
    logging.info(f"Model checkpoint saved at rollout_step {rollout_step}.")

    # Evaluate on validation set
    logging.info(f"Evaluating on validation set at rollout_step {rollout_step}...")
    gc.collect(); torch.cuda.empty_cache()
    with server.staged_rollout() as stage:
        if rollout_step:
            server.sync_policy_weights(model)
        stage.open_kv_cache()

        val_vllm_sampling_params = {
            "temperature": 0.0,
            "max_tokens": sampling_max_tokens,
            "n": 1, 
            "seed": seed,
            "stop": ["</answer>"],
            "include_stop_str_in_output": True, 
        }

        val_responses = server.generate_completions(val_prompts, val_vllm_sampling_params)
        val_responses = [resp.text for resp in val_responses]
        assert len(val_responses) == len(val_answers), f"Expected {len(val_answers)} validation responses, but got {len(val_responses)}"
    logging.info(f"Generated {len(val_responses)} validation responses at rollout_step {rollout_step}.")
    val_rewards, val_metadata = compute_rollout_rewards(reward_fn, val_responses, val_answers)
    val_reward_mean = val_rewards.mean().item()
    val_payload = {f"eval/{k}": (v.item() if isinstance(v, torch.Tensor) else v)
                   for k, v in val_metadata.items()}
    val_payload["eval/reward_mean"] = val_reward_mean
    val_payload["perf/eval_time"] = time.time() - eval_start_ts
    logging.info(
        f"Validation at rollout_step {rollout_step}: reward_mean={val_reward_mean:.4f}, "
        f"n={len(val_responses)}, took {time.time() - eval_start_ts:.1f}s"
    )
    # eval 和 train 挂在同一个 global_step 上，两条曲线在同一个 rollout 上对齐
    swanlab.log({**axis, **val_payload}, step=global_step)

if __name__ == "__main__":
    #Use ArgParse to parse command-line arguments for configuration
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", type=str, default="GRPO_seq", choices=["GRPO_seq", "GRPO_const", "Dr_GRPO", "RFT", "MaxRL"], help="Algorithm to use for training")
    parser.add_argument("--importance_reweighting_method", type=str, default="none", choices=["none", "noclip", "grpo", "gspo"], help="Importance reweighting method")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n_train_examples", type=int, default=6400, help="Number of training examples")
    parser.add_argument("--n_val_examples", type=int, default=1024, help="Number of validation examples")
    parser.add_argument("--num_rollout_steps", type=int, default=200, help="Number of rollout steps")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--rollout_batch_size", type=int, default=256, help="Rollout batch size")
    parser.add_argument("--train_batch_size", type=int, default=256, help="Training batch size")
    parser.add_argument("--group_size", type=int, default=8, help="Group size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=64, help="Gradient accumulation steps")
    parser.add_argument("--sampling_temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--sampling_max_tokens", type=int, default=1024, help="Sampling max tokens")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm")
    parser.add_argument("--model_id_or_dir", type=str, default="allenai/OLMo-2-0425-1B", help="Model ID or directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--prompt_template_type", type=str, default="r1_zero", choices=["question_only", "r1_zero", "r1_zero_three_shot_gsm8k"], help="Prompt template type")
    parser.add_argument("--vllm_max_model_len", type=int, default=2048, help="vLLM max model length")
    parser.add_argument("--vllm_enforce_eager", type=str, default="True", choices=["True", "False"], help="vLLM enforce eager")
    parser.add_argument("--vllm_max_num_seqs", type=int, default=32, help="vLLM max num seqs")
    parser.add_argument("--optimizer_name", type=str, choices=["AdamW8bit", "AdamW",], default="AdamW8bit", help="Optimizer name")
    parser.add_argument("--gradient_checkpointing_enable", type=str, default="True", choices=["True", "False"], help="Enable gradient checkpointing")
    parser.add_argument("--cliprange", type=float, default=0.2, help="Clip range")
    
    args = parser.parse_args()
    algorithm = args.algorithm
    importance_reweighting_method = args.importance_reweighting_method
    seed = args.seed
    n_train_examples = args.n_train_examples
    n_val_examples = args.n_val_examples
    num_rollout_steps = args.num_rollout_steps
    learning_rate = args.learning_rate
    rollout_batch_size = args.rollout_batch_size
    train_batch_size = args.train_batch_size
    group_size = args.group_size
    gradient_accumulation_steps = args.gradient_accumulation_steps
    sampling_temperature = args.sampling_temperature
    sampling_max_tokens = args.sampling_max_tokens
    max_grad_norm = args.max_grad_norm
    cliprange = args.cliprange
    prompt_template_type = args.prompt_template_type
    model_id_or_dir = args.model_id_or_dir
    vllm_max_model_len = args.vllm_max_model_len
    vllm_enforce_eager = True if args.vllm_enforce_eager.lower() == "true" else False
    vllm_max_num_seqs = args.vllm_max_num_seqs
    gradient_checkpointing_enable = True if args.gradient_checkpointing_enable.lower() == "true" else False
    device = args.device
    optimizer_name = args.optimizer_name

    assert rollout_batch_size % group_size == 0
    assert rollout_batch_size >= train_batch_size
    assert rollout_batch_size % train_batch_size == 0, "Rollout batch size must be divisible by train batch size"
    assert train_batch_size % gradient_accumulation_steps == 0
    assert train_batch_size % group_size == 0
    assert train_batch_size >= group_size

    # GRPO_constant: baseline = "mean" 、 advantage_normalizer = "std" 、loss_normalization = "constant" 
    # Dr_GRPO: baseline = "mean" 、 advantage_normalizer = "none" 、loss_normalization = "constant" 
    # RFT: baseline = "none" 、 advantage_normalizer = "none" 、loss_normalization = "constant" 
    # MaxRL(使用常数归一化) : baseline = "mean" 、 advantage_normalizer = "mean" 、 loss_normalization = "constant
    if algorithm == "GRPO_seq":
        baseline = "mean"
        advantage_normalizer = "std"
        loss_normalization = "sequence"
    elif algorithm == "GRPO_const":
        baseline = "mean"
        advantage_normalizer = "std"
        loss_normalization = "constant"
    elif algorithm == "Dr_GRPO":
        baseline = "mean"
        advantage_normalizer = "none"
        loss_normalization = "constant"
    elif algorithm == "RFT":
        baseline = "none"
        advantage_normalizer = "none"
        loss_normalization = "constant"
    elif algorithm == "MaxRL":
        baseline = "mean"
        advantage_normalizer = "mean"
        loss_normalization = "constant"
    normalization_constant = sampling_max_tokens * train_batch_size

    if rollout_batch_size > train_batch_size:
        on_off_policy = "off-policy"
        assert importance_reweighting_method != "none", "Off-policy training requires an importance reweighting method"
    else:
        on_off_policy = "on-policy"

    logging.info(f"Loading model and tokenizer for {model_id_or_dir} on device {device}...")
    model, tokenizer = get_model_and_tokenizer(model_id_or_dir, device, gradient_checkpointing_enable=gradient_checkpointing_enable)

    if optimizer_name == "AdamW":
        optimizer = torch.optim.AdamW(     
            model.parameters(), 
            lr=learning_rate, 
            betas=(0.9, 0.95), 
            weight_decay=0.0
        )

    if optimizer_name == "AdamW8bit":
        optimizer = AdamW8bit(
                    model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
                    )

    train_data_path = "data/gsm8k/train.jsonl"
    val_data_path = "data/gsm8k/test.jsonl"
    
    reward_fn =     {
                    "question_only": drgrpo_grader.question_only_reward_fn, 
                    "r1_zero": drgrpo_grader.r1_zero_reward_fn, 
                    "r1_zero_three_shot_gsm8k": drgrpo_grader.r1_zero_reward_fn
                    }[prompt_template_type]

    logging.info(f"Loading prompts and ground truths for template {prompt_template_type}...")
    with open(f"cs336_alignment/prompts/{prompt_template_type}.prompt", "r") as f:
        prompt_template = f.read()
    train_questions, train_answers, train_prompts = [], [], []

    with open(train_data_path, "r") as f:
        for i, line in enumerate(f):
            if i >= n_train_examples:
                break
            data = json.loads(line)
            question = data["question"]
            answer = data["answer"].split("####")[-1].strip()
            full_prompt = prompt_template.replace("{question}", question)
            train_questions.append(question)
            train_answers.append(answer)
            train_prompts.append(full_prompt)
    
    val_questions, val_answers, val_prompts = [], [], []
    with open(val_data_path, "r") as f:
        for i, line in enumerate(f):
            if i >= n_val_examples:
                break
            data = json.loads(line)
            question = data["question"]
            answer = data["answer"].split("####")[-1].strip()
            full_prompt = prompt_template.replace("{question}", question)
            val_questions.append(question)
            val_answers.append(answer)
            val_prompts.append(full_prompt)

    logging.info(f"Loaded {len(train_prompts)} training prompts and {len(val_prompts)} validation prompts.")
    
    weight_transfer_backend = os.getenv("WEIGHT_TRANSFER_BACKEND", "disk")

    logging.info("Starting vLLM server for GRPO training...")
    server = VLLMServer(
        model_id=model_id_or_dir,
        gpu_memory_utilization=0.5,              # 用上 AdamW8bit 省下的余量
        weight_transfer_backend=weight_transfer_backend,          # 默认值，写出来明确一点
        live_model_dir="/dev/shm/policy_live",   # 见下面
        max_model_len=vllm_max_model_len,
        enforce_eager=vllm_enforce_eager,
        max_num_seqs=vllm_max_num_seqs,
    )
    server.start()
    server.init_weight_sync("cuda:0")
    logging.info("vLLM server started successfully.")


    swanlab.init(project="cs336-alignment-offpolicy", 
                name=f"{algorithm}_{on_off_policy}_{prompt_template_type}_{rollout_batch_size}_{train_batch_size}_{group_size}_{gradient_accumulation_steps}_{learning_rate}_{vllm_max_model_len}_{vllm_max_num_seqs}_{seed}", 
                config={
                    "on_off_policy": on_off_policy,
                    "optimizer": optimizer_name,
                    "prompt_template_type": prompt_template_type,
                    "n_train_examples": n_train_examples, 
                    "n_val_examples": n_val_examples, 
                    "num_rollout_steps": num_rollout_steps, 
                    "learning_rate": learning_rate, 
                    "rollout_batch_size": rollout_batch_size, 
                    "train_batch_size": train_batch_size, 
                    "group_size": group_size, 
                    "gradient_accumulation_steps": gradient_accumulation_steps, 
                    "sampling_temperature": sampling_temperature, 
                    "sampling_max_tokens": sampling_max_tokens, 
                    "max_grad_norm": max_grad_norm,
                    "seed": seed,
                    "device": device,
                    "model_id_or_dir": model_id_or_dir,
                    "vllm_max_model_len": vllm_max_model_len,
                    "vllm_enforce_eager": vllm_enforce_eager,
                    "vllm_max_num_seqs": vllm_max_num_seqs,
                    "weight_transfer_backend" : weight_transfer_backend
                    }
    )

    # native step = 全局 optimizer step（单调递增、不回写），train/* 就按它画。
    # rollout 粒度的指标改挂 axis/rollout_step：两个 run 的 rollout_batch_size 相同，
    # 所以 rollout_step 正比于生成的样本数，才是 on/off-policy 公平对比的横轴
    # （optimizer step 在 off-policy 下会多出 num_train_steps 倍）。
    # 注意 define_metric 的 glob 只支持单个结尾 *，且必须在该指标第一次 log 之前调用。
    swanlab.define_metric("axis/*", hidden=True)
    for _group in ("rollout/*", "reward/*", "group/*", "perf/*", "eval/*"):
        swanlab.define_metric(_group, x_axis="axis/rollout_step")


    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n_prompts_per_rollout_batch = rollout_batch_size // group_size  
    num_train_steps = rollout_batch_size // train_batch_size

    # 每个 epoch 重新洗一次牌，跨 epoch 不会越界成空切片。
    # 默认配置 (200 * 32 == 6400) 下第一个 epoch 与原来的 perm 完全一致。
    needed = num_rollout_steps * n_prompts_per_rollout_batch
    perm = []
    while len(perm) < needed:
        perm.extend(rng.permutation(n_train_examples).tolist())
    perm = perm[:needed]

    # on-policy 下 ratio 恒为 1，各 importance reweighting 分支的梯度与 method="none" 完全等价，
    # 所以可以跳过整整一次 rollout batch 的前向。
    need_old_logp = (num_train_steps > 1) and (importance_reweighting_method != "none")
    effective_irm = importance_reweighting_method if need_old_logp else "none"
    if effective_irm != importance_reweighting_method:
        logging.info(
            f"on-policy (num_train_steps=1): skipping old_log_probs, "
            f"importance_reweighting_method '{importance_reweighting_method}' -> 'none' (gradient-equivalent)"
        )
    logging.info(
        f"[config] algorithm={algorithm} ({on_off_policy}) baseline={baseline} "
        f"advantage_normalizer={advantage_normalizer} loss_normalization={loss_normalization} "
        f"normalization_constant={normalization_constant}"
    )
    logging.info(
        f"[config] rollout_batch_size={rollout_batch_size} train_batch_size={train_batch_size} "
        f"num_train_steps={num_train_steps} group_size={group_size} "
        f"n_prompts_per_rollout_batch={n_prompts_per_rollout_batch} "
        f"gradient_accumulation_steps={gradient_accumulation_steps} "
        f"microbatch_size={train_batch_size // gradient_accumulation_steps} "
        f"importance_reweighting_method={importance_reweighting_method} -> {effective_irm}"
    )
    

    save_checkpoint_and_evaluate_interval = 10

    def make_axis(rs: int) -> dict[str, int]:
        """所有 log 都带上这三个轴，图可以在 UI 里随时换横轴。"""
        return {
            "axis/rollout_step": rs,
            "axis/samples":      rs * rollout_batch_size,
            "axis/global_step":  rs * num_train_steps,
        }

    for rollout_step in range(num_rollout_steps):
        axis = make_axis(rollout_step)
        rollout_first_global_step = rollout_step * num_train_steps

        if rollout_step % save_checkpoint_and_evaluate_interval == 0:
            save_checkpoint_and_evaluate(
                model=model,
                optimizer=optimizer,
                seed=seed,
                rollout_step=rollout_step,
                server=server,
                val_prompts=val_prompts,
                val_answers=val_answers,
                reward_fn=reward_fn,
                sampling_max_tokens=sampling_max_tokens,
                global_step=rollout_first_global_step,
                axis=axis,
            )

        now_ts = time.time()
        logging.info(f"Starting rollout rollout_step {rollout_step + 1}/{num_rollout_steps}...")

        # Sample prompts and ground truths for the current rollout_step
        sampled_prompts = [train_prompts[idx] for idx in perm[rollout_step * n_prompts_per_rollout_batch : (rollout_step + 1) * n_prompts_per_rollout_batch]]
        sampled_ground_truths = [train_answers[idx] for idx in perm[rollout_step * n_prompts_per_rollout_batch : (rollout_step + 1) * n_prompts_per_rollout_batch]]

        gc.collect(); torch.cuda.empty_cache()
        with server.staged_rollout() as stage:
            if rollout_step:
                server.sync_policy_weights(model)

            stage.open_kv_cache()

            vllm_sampling_params = {
                "temperature": sampling_temperature,
                "max_tokens": sampling_max_tokens,
                "n": group_size, 
                "seed": seed + rollout_step,  # Ensure different seeds for each rollout rollout_step
                "stop": ["</answer>"],
                "include_stop_str_in_output": True, 
            }

            rollout_responses = server.generate_completions(sampled_prompts, vllm_sampling_params)
            rollout_responses = [resp.text for resp in rollout_responses]
            
            assert len(rollout_responses) == len(sampled_prompts) * group_size, f"Expected {len(sampled_prompts) * group_size} rollout responses, but got {len(rollout_responses)}"
        rollout_time = time.time() - now_ts
        logging.info(f"Generated {len(rollout_responses)} rollout responses for rollout_step {rollout_step + 1}/{num_rollout_steps}. Took {rollout_time:.2f} seconds.")

        repeated_prompts = [p for p in sampled_prompts for _ in range(group_size)]
        repeated_ground_truths = [gt for gt in sampled_ground_truths for _ in range(group_size)]

        # Compute old log probabilities for the rollout responses if needed for importance reweighting.
        # 必须对【整个 rollout batch】一次性 tokenize：这样所有行共享同一个 L_max，
        # 后面 grpo_train_step 里按 train batch 重新 tokenize 得到的 L' 一定 <= 它，
        # 右 padding 保证列对齐，直接 old_log_probs[:, :L'] 截断即可。
        old_log_probs = None
        old_log_probs_time = 0.0     # on-policy 下这一步被跳过，记 0 以免 UnboundLocalError
        if need_old_logp:
            old_logp_ts = time.time()
            logging.info(f"Computing old log probabilities for rollout_step {rollout_step + 1}/{num_rollout_steps}")

            rollout_data = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
            rollout_input_ids, rollout_labels = rollout_data["input_ids"], rollout_data["labels"]

            # 用和训练一致的 microbatch 大小：整批 256 条做一次前向必然 OOM
            old_logp_microbatch_size = train_batch_size // gradient_accumulation_steps
            old_logp_chunks = []
            # OLMo-2 的 dropout 为 0，train/eval 模式在数值上等价；显式切 eval 只是为了
            # 万一换了带 dropout 的模型时，old 和 policy 两次前向不会拿到不同的 dropout mask。
            model.eval()
            with torch.no_grad():
                for j in range(0, rollout_input_ids.size(0), old_logp_microbatch_size):
                    mb = slice(j, min(j + old_logp_microbatch_size, rollout_input_ids.size(0)))
                    mb_out = get_response_log_probs(
                        model,
                        rollout_input_ids[mb].to(model.device),
                        rollout_labels[mb].to(model.device),
                        return_token_entropy=False,
                    )
                    old_logp_chunks.append(mb_out["log_probs"].detach().float())
            model.train()
            # (rollout_batch_size, L_max_global - 1)，留在 GPU 上：256 x 2047 x fp32 只有 ~2MB，
            # 而 grpo_train_step 里的 all_zero_group 掩码在 model.device 上，CPU 张量会被它索引炸掉。
            old_log_probs = torch.cat(old_logp_chunks, dim=0)
            del old_logp_chunks, rollout_data, rollout_input_ids, rollout_labels

            old_log_probs_time = time.time() - old_logp_ts
            logging.info(
                f"Computed old log probabilities for rollout_step {rollout_step + 1}/{num_rollout_steps}, "
                f"shape={tuple(old_log_probs.shape)}, took {old_log_probs_time:.2f}s"
            )

        # rollout 级指标：挂在这个 rollout 的第一个 global step 上
        swanlab.log({
            **axis,
            "perf/rollout_time": rollout_time,
            "perf/old_log_probs_time": old_log_probs_time,
        }, step=rollout_first_global_step)

        for train_step in range(num_train_steps):
            logging.info(f"Starting GRPO training step {train_step + 1}/{num_train_steps}, rollout_step {rollout_step + 1}/{num_rollout_steps}")

            sl = slice(train_step * train_batch_size, (train_step + 1) * train_batch_size)
            # Perform a GRPO training rollout_step
            batch_prompts = repeated_prompts[sl]
            batch_rollout_responses = rollout_responses[sl]
            batch_ground_truths = repeated_ground_truths[sl]

            batch_old_log_probs = old_log_probs[sl] if need_old_logp else None
            global_step = rollout_first_global_step + train_step

            loss, metadata = grpo_train_step(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=max_grad_norm,
                reward_fn=reward_fn,
                repeated_prompts=batch_prompts,
                rollout_responses=batch_rollout_responses,
                repeated_ground_truths=batch_ground_truths,
                old_log_probs=batch_old_log_probs,
                group_size=group_size,
                baseline=baseline,
                advantage_eps=1e-6,
                advantage_normalizer=advantage_normalizer,
                importance_reweighting_method=effective_irm,
                cliprange=cliprange,
                loss_normalization=loss_normalization,
                normalization_constant=normalization_constant
            )
            # 每个 train step 一个点：off-policy 下能直接看出第 2、3 个 train step 上
            # train/clip_frac、train/ratio_std 是不是抬起来了
            swanlab.log({**axis, "train/loss": loss.item(), **metadata}, step=global_step)

            logging.info(
                f"Completed GRPO training step {train_step + 1}/{num_train_steps}, "
                f"rollout_step {rollout_step + 1}/{num_rollout_steps} (global_step {global_step}). "
                f"loss={loss.item():.4f}, reward={metadata.get('rollout/reward_mean', float('nan')):.3f}, "
                f"kept={metadata.get('train/kept_frac', float('nan')):.2f}, "
                f"grad_norm={metadata.get('train/grad_norm', float('nan')):.3f}"
            )
            logging.debug(f"Full metadata: { {k: round(v, 5) for k, v in metadata.items()} }")
        logging.info(f"Completed GRPO training rollout_step {rollout_step + 1}/{num_rollout_steps}")

    logging.info("GRPO training completed successfully. Running final evaluation...")

    save_checkpoint_and_evaluate(
        model=model,
        optimizer=optimizer,
        seed=seed,
        rollout_step=num_rollout_steps,
        server=server,
        val_prompts=val_prompts,
        val_answers=val_answers,
        reward_fn=reward_fn,
        sampling_max_tokens=sampling_max_tokens,
        global_step=num_rollout_steps * num_train_steps,
        axis=make_axis(num_rollout_steps),
    )

    swanlab.finish()