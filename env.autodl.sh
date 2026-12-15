export UV_NO_SYNC=1
export UV_CACHE_DIR=/root/autodl-tmp/.uv-cache
export UV_LINK_MODE=copy
export HF_HOME=/autodl-fs/data/hf
export HF_ENDPOINT=https://hf-mirror.com
export no_proxy="localhost,127.0.0.1,::1,tsinghua.edu.cn,sjtu.edu.cn,hf-mirror.com,aliyun.com,jcloud.sjtu.edu.cn"
export GPU_DEVICE=autodl

# 权重同步后端。这台是原生 Linux 容器（kernel 5.15.0-94-generic，
# /dev/nvidia0 等齐全），CUDA IPC 实测可用：test_cuda_ipc.py 的跨进程
# 张量传递通过，sum 完全一致。ipc 走 GPU -> GPU 直传，省掉 disk 后端
# 每步约 6 秒的序列化与搬运。
# 注意 start_server 会为 ipc 设 VLLM_ALLOW_INSECURE_SERIALIZATION=1，
# 因为 ipc 要通过 HTTP 传 pickle；只绑 127.0.0.1，单租户容器里风险有限。
export WEIGHT_TRANSFER_BACKEND=ipc
