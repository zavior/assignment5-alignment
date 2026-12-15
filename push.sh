#!/usr/bin/env bash
# 4080S → AutoDL 单向推送。用法：./push.sh  或  ./push.sh -n（dry run）
set -euo pipefail

HOST=autodl
REMOTE=/root/proj            # 代码 + .venv，系统盘，随「保存镜像」一起保存
TMP=/root/autodl-tmp         # 训练产出 + uv cache，快盘，实例释放即丢
FS=/autodl-fs/data           # 模型权重 + wheels，跨实例持久
UV=/root/.local/bin/uv
LOG=.push.log
WHEEL="wheels/flash_attn-2.8.3+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 日志只留最近 2000 行。旧版把 rsync --info=progress2 的 \r 刷屏全写进来，
# 一个月就涨到 608MB，所以这里既截断旧日志，也不再用 progress2。
if [ -f "$LOG" ]; then tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
exec > >(tee -a "$LOG") 2>&1
STEP="启动"
trap 'echo -e "\n\033[31m[失败]\033[0m 卡在：$STEP（已耗时 ${SECONDS}s），详见 $LOG"' ERR
step() { STEP="$1"; echo -e "\n\033[36m==> [${SECONDS}s] $1\033[0m"; }

echo "===== $(date '+%F %T') push 开始 ====="

DRY=""
if [ "${1:-}" = "-n" ]; then
  DRY="-n --itemize-changes"
  echo "模式：DRY RUN"
fi

step "检查 git 版本"
VER=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain)" ]; then
  VER="${VER}-dirty"
  echo "工作区有未提交改动："
  git status --short | head -20
fi
echo "版本号：$VER"

step "自检：flash-attn 本地 wheel"
# uv.lock 把 flash-attn 钉在项目根的相对路径 wheels/…whl 上（AutoDL 下不了
# GitHub release：302 之后 0 字节）。两端都必须有这个文件，否则 uv sync 直接失败。
if [ ! -f "$WHEEL" ]; then
  echo "缺少 $WHEEL"
  echo "在能访问 GitHub 的机器上下载后放进 wheels/，URL 见 pyproject.toml 注释。"
  exit 1
fi
echo "$(ls -lh "$WHEEL" | awk '{print $5}')  $WHEEL"

step "rsync 推送代码到 $HOST:$REMOTE"
# 几个 --exclude 刻意不带结尾斜杠：远端 data/outputs/checkpoints/wheels 是软链
# 而不是目录，带斜杠的模式匹配不到软链，--delete 会把它们删掉再靠下一步重建。
rsync -azhi --delete --stats $DRY \
  --filter=':- .gitignore' \
  --exclude .git --exclude .venv --exclude .bak \
  --exclude outputs --exclude checkpoints --exclude data --exclude wheels \
  --exclude VERSION --exclude "$LOG" \
  ./ "$HOST:$REMOTE/"

step "rsync 推送 wheels 到 $HOST:$FS/wheels（不带 --delete，保住远端的 torch wheel）"
rsync -azh --stats $DRY wheels/ "$HOST:$FS/wheels/"

[ -n "$DRY" ] && { echo -e "\n\033[33mDRY RUN 结束\033[0m"; exit 0; }

step "远端建目录、挂软链、同步环境"
# 不再开 -R 反向代理：flash-attn 改走本地 wheel 后，远端只需要访问
# sjtu 镜像（torch，约 3MB/s）和清华 PyPI，都是国内直连。旧版无条件把
# https_proxy 指向 127.0.0.1:7897，一旦本地没开代理，所有下载全挂。
ssh -t "$HOST" "set -e
  mkdir -p $REMOTE $TMP/outputs $TMP/checkpoints $FS/data $FS/hf $FS/wheels
  ln -sfn $TMP/outputs     $REMOTE/outputs
  ln -sfn $TMP/checkpoints $REMOTE/checkpoints
  ln -sfn $FS/data         $REMOTE/data
  ln -sfn $FS/wheels       $REMOTE/wheels
  echo $VER > $REMOTE/VERSION
  cd $REMOTE
  source env.autodl.sh
  $UV sync --locked --extra gpu
  df -h / $TMP | awk 'NR==1 || /autodl|overlay/'"

step "完成"
echo -e "\033[32m[成功]\033[0m $VER -> $HOST:$REMOTE，总耗时 ${SECONDS}s"
