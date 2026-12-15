export UV_NO_SYNC=1
export HF_ENDPOINT=https://hf-mirror.com
export GPU_DEVICE=4080super
# ~/.bashrc 第 121-122 行把 http(s)_proxy 全局设成了 127.0.0.1:7897
# （Windows 侧的 Clash，WSL 镜像网络模式下可达），但 no_proxy 只豁免了
# localhost。结果清华 PyPI、sjtu 镜像、hf-mirror 全都绕代理走一圈。
# 这里把国内源直连，uv sync / HF 下载都快不少。
export no_proxy="localhost,127.0.0.1,::1,tsinghua.edu.cn,sjtu.edu.cn,hf-mirror.com,aliyun.com,jcloud.sjtu.edu.cn"
export NO_PROXY="$no_proxy"
