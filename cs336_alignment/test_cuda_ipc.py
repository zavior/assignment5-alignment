"""最小 CUDA IPC 连通性测试：两个进程、一个张量，不涉及 vLLM。

用途：判断 rebuild_cuda_tensor 的 cudaErrorInvalidResourceHandle 是
      vLLM/sleep mode 的问题，还是这台机器上 CUDA IPC 根本不可用。

torch.multiprocessing 的 Queue 传 CUDA 张量时，内部走的正是
reduce_tensor / rebuild_cuda_tensor —— 和 vLLM 的 ipc 后端同一条路。

    python test_cuda_ipc.py
"""

import os
import platform
import sys
import traceback

import torch
import torch.multiprocessing as mp


def platform_report() -> None:
    print("=" * 60)
    print("平台信息")
    print("=" * 60)
    print(f"  kernel      : {platform.uname().release}")
    try:
        with open("/proc/version") as f:
            procver = f.read().strip()
    except OSError:
        procver = "(读不到 /proc/version)"
    print(f"  /proc/version: {procver}")

    is_wsl = "microsoft" in procver.lower() or "wsl" in platform.uname().release.lower()
    print(f"  WSL         : {'是' if is_wsl else '否'}")
    if is_wsl:
        print()
        print("  >>> WSL2 不支持 CUDA IPC。cudaIpcGetMemHandle/cudaIpcOpenMemHandle")
        print("  >>> 在 WSL 的 GPU 虚拟化层上不可用，这会直接导致你看到的")
        print("  >>> cudaErrorInvalidResourceHandle。如果这里是'是'，ipc 后端")
        print("  >>> 这条路就走不通，不用再在 vLLM 侧调了。")

    print(f"  torch       : {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
        print(f"  CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES', '(未设置)')}")
    else:
        print("  GPU         : 不可用")
    alloc_conf = os.environ.get("PYTORCH_ALLOC_CONF", "") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    print(f"  ALLOC_CONF  : {alloc_conf or '(未设置)'}")
    if "expandable_segments" in alloc_conf.lower():
        print("  >>> 开着 expandable_segments，它和 CUDA IPC 不兼容，先去掉")
    print()


def child(queue, result):
    """子进程：从队列取张量，内部触发 rebuild_cuda_tensor。"""
    try:
        tensor = queue.get(timeout=60)
        value = tensor.sum().item()
        result.put(("ok", f"收到 shape={tuple(tensor.shape)} device={tensor.device} sum={value}"))
    except Exception:
        result.put(("fail", traceback.format_exc()))


def main() -> int:
    platform_report()

    if not torch.cuda.is_available():
        print("没有可用的 CUDA 设备，测试跳过。请在那台 4080 Super 上运行。")
        return 2

    print("=" * 60)
    print("CUDA IPC 跨进程传张量")
    print("=" * 60)

    ctx = mp.get_context("spawn")
    queue, result = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=child, args=(queue, result))
    proc.start()

    # 父进程分配并发送。注意必须在子进程读完之前保持 tensor 存活，
    # 否则物理页被释放，子进程映射到的就是无效内存。
    tensor = torch.ones(1024, 1024, device="cuda")
    expected = tensor.sum().item()
    print(f"  父进程: 发送 1024x1024 的全 1 张量, sum={expected}")
    queue.put(tensor)

    status, detail = result.get(timeout=120)
    proc.join(timeout=30)

    print(f"  子进程: {detail}" if status == "ok" else "  子进程失败:")
    if status != "ok":
        print("    " + detail.replace("\n", "\n    "))
        print()
        print(">>> CUDA IPC 在这台机器上不可用。")
        print(">>> vLLM 的 ipc 权重同步后端依赖的就是这条路，换参数救不回来。")
        return 1

    print()
    print(">>> CUDA IPC 本身是通的。")
    print(">>> 那么问题出在 vLLM 这一侧 —— 下一步做 sleep mode 的 A/B（见回复）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
