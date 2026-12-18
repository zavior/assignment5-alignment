"""验证整条奖励链路：答案提取 + response 格式 + grader。不需要 GPU。

    uv run python cs336_alignment/check_reward_fn.py

它回答三个问题：
  1. ground_truth 该传完整的 "{rationale} #### {answer}" 还是只传答案？
  2. grader 期望的 response 里要不要包含开头的 <think>？
  3. 千分位逗号之类的格式差异会不会把正确答案判成错的？
"""

import json
import sys
from pathlib import Path

from cs336_alignment import drgrpo_grader

REWARD_FN = drgrpo_grader.r1_zero_reward_fn
DATA = Path("data/gsm8k/train.jsonl")
N = 5


def load(n: int):
    rows = []
    with DATA.open() as handle:
        for i, line in enumerate(handle):
            if i >= n:
                break
            rows.append(json.loads(line))
    return rows


def main() -> int:
    rows = load(N)
    print("=" * 74)
    print("1. ground_truth 的形式")
    print("=" * 74)
    for row in rows[:3]:
        full = row["answer"]
        extracted = full.split("####")[-1].strip()
        print(f"  原始(末 60 字): ...{full[-60:]!r}")
        print(f"  切分后         : {extracted!r}")
        print()

    # 候选的 response 形态。r1_zero 模板以 "Assistant: <think>" 结尾，
    # 所以 vLLM 返回的 completion.text 是从 <think> 之后开始的。
    def candidates(answer: str) -> dict[str, str]:
        return {
            "不含<think>(实际返回的形态)": f" We compute it. </think> <answer> {answer} </answer>",
            "含<think>(手工补上)": f"<think> We compute it. </think> <answer> {answer} </answer>",
            "答案两侧无空格": f" We compute it. </think> <answer>{answer}</answer>",
            "缺少</think>": f" We compute it. <answer> {answer} </answer>",
            "纯答案无标签": f"{answer}",
        }

    print("=" * 74)
    print("2. 正确答案 + 不同 response 形态 -> reward")
    print("=" * 74)
    gt = rows[0]["answer"].split("####")[-1].strip()
    print(f"  (用第一题，正确答案 = {gt!r})\n")
    for name, response in candidates(gt).items():
        try:
            out = REWARD_FN(response, gt)
        except Exception as exc:
            print(f"  {name:<28} 抛异常: {type(exc).__name__}: {exc}")
            continue
        print(f"  {name:<28} {out}")
    print()
    print("  >>> '不含<think>' 那行的 reward 必须是 1。如果它是 0 而")
    print("  >>> '含<think>' 是 1，说明 grader 要求 response 自带 <think>，")
    print("  >>> 那就得在送进 reward_fn 之前手工拼回去。")
    print()

    print("=" * 74)
    print("3. 传完整 ground_truth（当前的写法）vs 只传答案")
    print("=" * 74)
    n_full_ok = n_split_ok = 0
    for row in rows:
        full = row["answer"]
        answer = full.split("####")[-1].strip()
        response = f" We compute it. </think> <answer> {answer} </answer>"
        r_full = REWARD_FN(response, full)
        r_split = REWARD_FN(response, answer)
        n_full_ok += r_full.get("reward", 0) > 0.5
        n_split_ok += r_split.get("reward", 0) > 0.5
        print(f"  答案 {answer:>10}  传完整 -> reward={r_full.get('reward')}   "
              f"只传答案 -> reward={r_split.get('reward')}")
    print()
    print(f"  传完整 ground_truth 的正确率: {n_full_ok}/{len(rows)}")
    print(f"  只传答案   的正确率        : {n_split_ok}/{len(rows)}")
    if n_full_ok == 0 and n_split_ok == len(rows):
        print("  >>> 确认：必须按 #### 切分。当前写法会让 reward 恒为 0、梯度恒为 0。")
    print()

    print("=" * 74)
    print("4. 格式鲁棒性（千分位逗号等）")
    print("=" * 74)
    probes = [("1000", "1,000"), ("1,000", "1000"), ("42", "42.0"), ("42", " 42 ")]
    for gt_v, pred_v in probes:
        response = f" x </think> <answer> {pred_v} </answer>"
        out = REWARD_FN(response, gt_v)
        print(f"  ground_truth={gt_v!r:<10} 模型输出={pred_v!r:<10} -> reward={out.get('reward')}")
    print()
    print("  >>> 如果 1000 vs 1,000 判成错，而你的数据里有千分位，")
    print("  >>> 那一部分正确答案会被白白判零。")
    return 0


if __name__ == "__main__":
    sys.exit(main())