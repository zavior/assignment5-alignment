#!/usr/bin/env bash
# 参数组合串行跑：一个 run 一个日志，失败不中断后续，跑完打汇总表，可选自动关机。
#
#   ./sweep.sh         跑 RUNS 里的全部组合
#   ./sweep.sh -c      配置自检：每个组合只跑 1 步，验证参数组合自洽
#   ./sweep.sh -n      只打印将要执行的命令，不执行
#   ./sweep.sh -k      全部正常跑完后关机（默认不关；关机前有 60s 宽限期）
# 可叠加，例如 ./sweep.sh -c -n
#
# 刻意不开 set -e：第 3 个组合崩了，第 4~8 个要继续跑完，而不是整批跟着死。
set -uo pipefail

# ============================================================================
# 在这里填参数组合。一行一个 run，格式： 名字 | 传给 grpo.py 的参数
# 名字只用于日志文件名和汇总表，取短一点、能区分就行。
#
# 注意：名字必须能区分你正在 sweep 的那个维度，否则跑完分不清谁是谁。
# swanlab 的 run name 目前只含 template/batch/group/accum/lr/seed，不含
# vllm_* 和 grpo_train_step 的那八个开关 —— sweep 那些维度之前，先让
# swanlab 的 name 或 config 能区分它们，不然一夜跑完回来对不上号。
# ============================================================================
RUNS=(
  "GRPO_seq_s42 | --algorithm GRPO_seq --num_rollout_steps 100 --prompt_template_type r1_zero --learning_rate 1e-5 --seed 42 --gradient_accumulation_steps 32 --gradient_checkpointing_enable False --vllm_enforce_eager False"
  "GRPO_const_s42 | --algorithm GRPO_const --num_rollout_steps 100 --prompt_template_type r1_zero --learning_rate 1e-5 --seed 42 --gradient_accumulation_steps 32 --gradient_checkpointing_enable False --vllm_enforce_eager False"
  "Dr_GRPO_s42 | --algorithm Dr_GRPO --num_rollout_steps 100 --prompt_template_type r1_zero --learning_rate 1e-5 --seed 42 --gradient_accumulation_steps 32 --gradient_checkpointing_enable False --vllm_enforce_eager False"
  "MaxRL_s42 | --algorithm MaxRL --num_rollout_steps 100 --prompt_template_type r1_zero --learning_rate 1e-5 --seed 42 --gradient_accumulation_steps 32 --gradient_checkpointing_enable False --vllm_enforce_eager False"
  "RFT_s42_200 | --algorithm RFT --num_rollout_steps 200 --prompt_template_type r1_zero --learning_rate 1e-5 --seed 42 --gradient_accumulation_steps 32 --gradient_checkpointing_enable False --vllm_enforce_eager False"
)

# ============================================================================
# 下面一般不用改
# ============================================================================
SCRIPT=cs336_alignment/grpo.py   # 必须以脚本路径调用：grpo.py 里 import
                                 # vllm_utils_single_gpu 是裸导入，靠 sys.path[0]
PYTHON="${PYTHON:-.venv/bin/python}"
CHECK_STEPS=1                    # -c 模式下每个组合跑几步
GRACE=60                         # 关机前的宽限秒数
VRAM_FREE_MB=2000                # 两个 run 之间，显存要降到这个数以下才继续
VRAM_WAIT=180                    # 最多等多少秒

cd "$(dirname "$0")" || exit 1   # 必须在仓库根目录：data/ 和 prompts/ 是相对路径

DRY=0; CHECK=0; SHUTDOWN=0
for a in "$@"; do
  case "$a" in
    -n) DRY=1 ;;
    -c) CHECK=1 ;;
    -k) SHUTDOWN=1 ;;
    *) echo "未知参数：$a（可用：-n 空跑，-c 自检，-k 跑完关机）"; exit 1 ;;
  esac
done

if [ "${#RUNS[@]}" -eq 0 ]; then
  echo "RUNS 是空的：先在脚本顶部填入参数组合。"
  exit 1
fi

# 环境：非交互 shell 读不到 .bashrc，所以这里显式 source 一次。
if [ -d /autodl-fs ] && [ -f env.autodl.sh ]; then
  . ./env.autodl.sh
elif [ -f env.local.sh ]; then
  . ./env.local.sh
fi
# 模型已完整缓存在 HF_HOME 时建议打开：避免每次启动都去 hf-mirror 核对文件列表，
# 那个公共镜像的 API 配额是所有人共享的，撞上打满会报 429。
# 代价：之后要下载新模型得临时 HF_HUB_OFFLINE=0。
# export HF_HUB_OFFLINE=1
#
# 日志里不要进度条：\r 刷屏会把日志撑大（之前 .push.log 就这么涨到 608MB）。
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1

# vLLM 服务器是 subprocess.Popen(["vllm", ...]) 起的，所以 .venv/bin 必须在
# PATH 上。直接用 .venv/bin/python 调用不会把它加进去（uv run 会，所以手动
# 跑时碰不到这个问题），否则会在 server.start() 处抛 FileNotFoundError: 'vllm'
# —— 而且要等模型加载完才暴露。
PY_BIN_DIR="$(cd "$(dirname "$PYTHON")" 2>/dev/null && pwd)" || PY_BIN_DIR=""
[ -n "$PY_BIN_DIR" ] && export PATH="$PY_BIN_DIR:$PATH"
if ! command -v vllm >/dev/null 2>&1; then
  echo "PATH 上找不到 vllm —— grpo.py 会在 server.start() 处失败。"
  echo "  PYTHON=$PYTHON"
  echo "  推出的 bin 目录=${PY_BIN_DIR:-(解析失败)}"
  echo "  当前目录=$(pwd)"
  exit 1
fi

STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR="outputs/sweep-$STAMP"    # outputs 在 AutoDL 上软链到数据盘：关机后还在，释放就没了
[ "$DRY" = 0 ] && mkdir -p "$LOGDIR"

# 版本号：4080S 上有 .git 用 git；AutoDL 上 push.sh 排除了 .git，但它会把
# 版本写进 VERSION 文件，所以那边回退读文件。两边都拿不到才是 unknown。
VER="$(git rev-parse --short HEAD 2>/dev/null || true)"
if [ -n "$VER" ]; then
  [ -n "$(git status --porcelain 2>/dev/null)" ] && VER="${VER}-dirty"
else
  VER="$(cat VERSION 2>/dev/null || true)"
fi
[ -z "$VER" ] && VER=unknown

echo "===== sweep $STAMP ====="
echo "代码版本：$VER"
echo "组合数量：${#RUNS[@]}"
echo "日志目录：$LOGDIR"
[ "$CHECK" = 1 ] && echo "模式：配置自检（每个组合 $CHECK_STEPS 步）"
[ "$DRY" = 1 ] && echo "模式：空跑，只打印命令"
[ "$SHUTDOWN" = 1 ] && echo "跑完后：关机（前有 ${GRACE}s 宽限期）"

if [ -z "${TMUX:-}" ] && [ "$DRY" = 0 ]; then
  echo
  echo "警告：不在 tmux 里。ssh 一断这个脚本就死了。"
  echo "      建议先 tmux new -s sweep，再在里面跑。"
  echo "      10 秒后继续，Ctrl-C 取消。"
  sleep 10
fi

# 等显存释放：上一个 run 崩溃时可能留下 vLLM 进程占着卡。
# 这里只等待和告警，不主动 kill —— 4080S 是共用机器，不能误杀别人的进程。
wait_for_vram() {
  command -v nvidia-smi >/dev/null || return 0
  local waited=0 used
  while [ "$waited" -lt "$VRAM_WAIT" ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-0}" -le "$VRAM_FREE_MB" ] && return 0
    [ "$waited" = 0 ] && echo "  等显存释放（当前 ${used}MiB）……"
    sleep 5; waited=$((waited + 5))
  done
  echo "  警告：等了 ${VRAM_WAIT}s 显存仍是 ${used}MiB，可能有残留进程占着卡。"
  echo "        检查：nvidia-smi / pgrep -af 'vllm serve'"
  return 1
}

NAMES=(); CODES=(); SECS=()
FAILED=0

for entry in "${RUNS[@]}"; do
  name="${entry%%|*}"
  name="${name#"${name%%[![:space:]]*}"}"   # 去掉首尾空格，不借道 xargs：
  name="${name%"${name##*[![:space:]]}"}"   # 名字里若有引号，xargs 会解析掉
  args="${entry#*|}"
  args="${args#"${args%%[![:space:]]*}"}"
  [ "$CHECK" = 1 ] && args="$args --num_rollout_steps $CHECK_STEPS"
  log="$LOGDIR/${name}.log"

  echo
  echo "────────────────────────────────────────────────────────────"
  echo "[$(date '+%H:%M:%S')] $name"
  echo "  $PYTHON $SCRIPT $args"
  echo "  日志：$log"

  if [ "$DRY" = 1 ]; then
    NAMES+=("$name"); CODES+=("-"); SECS+=("0")
    continue
  fi

  wait_for_vram

  t0=$SECONDS
  # shellcheck disable=SC2086
  $PYTHON "$SCRIPT" $args > "$log" 2>&1
  code=$?
  dt=$((SECONDS - t0))

  NAMES+=("$name"); CODES+=("$code"); SECS+=("$dt")
  if [ "$code" = 0 ]; then
    echo "  [成功] 耗时 ${dt}s"
  else
    FAILED=$((FAILED + 1))
    echo "  [失败] 退出码 $code，耗时 ${dt}s"
    echo "  最后 15 行："
    tail -15 "$log" | sed 's/^/    /'
  fi
done

echo
echo "════════════════════════════════════════════════════════════"
printf "%-22s %6s %9s\n" "run" "exit" "seconds"
for i in "${!NAMES[@]}"; do
  printf "%-22s %6s %8ss\n" "${NAMES[$i]}" "${CODES[$i]}" "${SECS[$i]}"
done
echo "────────────────────────────────────────────────────────────"
echo "版本 $VER，共 ${#NAMES[@]} 个，失败 $FAILED 个，总耗时 ${SECONDS}s"
echo "日志：$LOGDIR"

[ "$DRY" = 1 ] && exit 0

if [ "$FAILED" -gt 0 ]; then
  echo
  echo "有失败的组合，不关机（留着机器给你查）。"
  exit 1
fi

if [ "$SHUTDOWN" = 1 ]; then
  echo
  echo "给 swanlab 留 30s 上传尾部数据……"   # 它是异步同步的，立刻关机会丢最后一段
  sleep 30
  echo
  echo "全部成功，${GRACE} 秒后关机。按 Ctrl-C 取消。"
  for ((i = GRACE; i > 0; i--)); do printf "\r  倒计时 %3ds " "$i"; sleep 1; done
  echo
  echo "关机中。注意：关机不等于释放 —— autodl-tmp 上的 outputs/checkpoints 仍在，"
  echo "要释放实例的话，先把要保留的东西挪到 /autodl-fs。"
  shutdown -h now || poweroff || echo "关机命令失败，机器还开着，请手动关。"
fi
