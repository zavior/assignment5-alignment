#!/usr/bin/env bash
# 4080S → AutoDL 单向推送。
#   ./push.sh        推送；只有 pyproject.toml / uv.lock 变了才同步环境
#   ./push.sh -n     dry run，只看 rsync 会动哪些文件
#   ./push.sh -s     强制同步环境（远端 venv 被手工动过时用）
set -euo pipefail

HOST=autodl
REMOTE=/root/proj            # 代码 + .venv，系统盘，随「保存镜像」一起保存
TMP=/root/autodl-tmp         # 训练产出 + uv cache，快盘，实例释放即丢
FS=/autodl-fs/data           # 模型权重 + wheels，跨实例持久
UV=/root/.local/bin/uv       # 远端的 uv
# 本地的 uv：~/.local/bin 只在交互式 shell 的 PATH 上，脚本被 ssh 调用时拿不到，
# 所以这里显式解析一次，和远端的 UV 对称。
LUV="$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")"
LOG=.push.log
STAMP=.push-stamp            # 上次成功同步时 pyproject+lock 的指纹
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
FORCE_SYNC=0
for a in "$@"; do
  case "$a" in
    -n) DRY="-n --itemize-changes"; echo "模式：DRY RUN" ;;
    -s|--sync) FORCE_SYNC=1; echo "模式：强制同步环境" ;;
    *) echo "未知参数：$a（可用：-n dry run，-s 强制同步）"; exit 1 ;;
  esac
done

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

step "判断是否需要同步环境"
# 旧版每次都在远端跑 uv sync --locked。--locked 的语义是「断言 lock 与 pyproject
# 一致」，为此要把整个依赖图重新解析核对一遍：AutoDL 无卡模式下空跑一次 4 分 31 秒。
# 现在分两层：
#   1) 指纹没变 → 依赖根本没动过，整步跳过，push 就是纯 rsync；
#   2) 指纹变了 → 在本地（核多、cache 热）用 uv lock --check 验证 lock 的正确性，
#      远端于是只需 --frozen 照着装，不必再推导一遍。
# 安全性没少：「改了 pyproject 却忘了重新 lock」仍然会被抓住，而且抓得更早。
FINGERPRINT=$(sha256sum pyproject.toml uv.lock | sha256sum | awk '{print $1}')
NEED_SYNC=1
if [ "$FORCE_SYNC" = "1" ]; then
  echo "强制同步（-s）"
elif [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$FINGERPRINT" ]; then
  NEED_SYNC=0
  echo "pyproject.toml 与 uv.lock 自上次成功同步后未变，跳过环境同步。"
  echo "（远端 venv 若被手工动过，用 ./push.sh -s 强制同步）"
else
  echo "依赖声明有变动，本地校验 lock 与 pyproject 是否一致……"
  # 先确认 uv 真的能跑，再谈校验结果：否则「找不到 uv」会被误报成「lock 不一致」。
  if [ ! -x "$LUV" ]; then
    echo
    echo "找不到本地 uv（PATH 和 \$HOME/.local/bin/uv 都没有）。"
    echo "校验这一步需要它。装好后重试，或用 ./push.sh -s 跳过校验直接同步。"
    exit 1
  fi
  if ! "$LUV" lock --check; then
    echo
    echo "uv.lock 与 pyproject.toml 不一致：先在本地跑 uv lock 重新生成，再 push。"
    exit 1
  fi
fi

step "rsync 推送代码到 $HOST:$REMOTE"
# 几个 --exclude 刻意不带结尾斜杠：远端 data/outputs/checkpoints/wheels 是软链
# 而不是目录，带斜杠的模式匹配不到软链，--delete 会把它们删掉再靠下一步重建。
rsync -azhi --delete --stats $DRY \
  --filter=':- .gitignore' \
  --exclude .git --exclude .venv --exclude .bak \
  --exclude outputs --exclude checkpoints --exclude data --exclude wheels \
  --exclude VERSION --exclude "$LOG" --exclude "$STAMP" \
  ./ "$HOST:$REMOTE/"

step "rsync 推送 wheels 到 $HOST:$FS/wheels（不带 --delete，保住远端的 torch wheel）"
rsync -azh --stats $DRY wheels/ "$HOST:$FS/wheels/"

[ -n "$DRY" ] && { echo -e "\n\033[33mDRY RUN 结束\033[0m"; exit 0; }

if [ "$NEED_SYNC" = "1" ]; then
  SYNC_CMD="$UV sync --frozen --extra gpu"
else
  SYNC_CMD="echo '跳过 uv sync（依赖未变）'"
fi

step "远端建目录、挂软链$([ "$NEED_SYNC" = "1" ] && echo "、同步环境")"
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
  $SYNC_CMD
  df -h / $TMP | awk 'NR==1 || /autodl|overlay/'"

# 指纹只在整条链路成功之后才写，否则下次会误以为已经同步过。
[ "$NEED_SYNC" = "1" ] && echo "$FINGERPRINT" > "$STAMP"

step "完成"
echo -e "\033[32m[成功]\033[0m $VER -> $HOST:$REMOTE，总耗时 ${SECONDS}s"
