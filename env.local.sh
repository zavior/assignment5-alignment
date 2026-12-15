export UV_NO_SYNC=1
export HF_ENDPOINT=https://hf-mirror.com
export GPU_DEVICE=4080super
# ~/.bashrc 第 121-122 行把 http(s)_proxy 全局设成了 127.0.0.1:7897
# （Windows 侧的 Clash，WSL 镜像网络模式下可达），但 no_proxy 只豁免了
# localhost。结果清华 PyPI、sjtu 镜像、hf-mirror 全都绕代理走一圈。
# 这里把国内源直连，uv sync / HF 下载都快不少。
export no_proxy="localhost,127.0.0.1,::1,tsinghua.edu.cn,sjtu.edu.cn,hf-mirror.com,aliyun.com,jcloud.sjtu.edu.cn"
export NO_PROXY="$no_proxy"

# 权重同步后端。声明的是「这台机器能做什么」，不是偏好：
# 4080S 跑在 WSL2 上（kernel 6.18.33.2-microsoft-standard-WSL2），
# 而 WSL 的 GPU 虚拟化层没有实现 legacy CUDA IPC
# （cudaIpcGetMemHandle / cudaIpcOpenMemHandle），所以 ipc 后端在这里
# 必然失败，症状是 rebuild_cuda_tensor 抛 cudaErrorInvalidResourceHandle。
# 用 cs336_alignment/test_cuda_ipc.py 可以复现这个判断。
# disk 后端慢（权重走 GPU -> host -> /dev/shm -> GPU，实测约 6s/步），
# 但在 WSL2 上是唯一可行的路。
export WEIGHT_TRANSFER_BACKEND=disk
