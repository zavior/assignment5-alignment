"""
Single-GPU (colocated) vLLM helpers for vLLM 0.19.1.

Targets the API that actually ships in 0.19.1: the trainer side is the old
static-method style (IPCWeightTransferEngine.trainer_send_weights), not the
WeightTransferTrainerFactory / ModuleSource abstraction from later releases.

What changed versus the two-GPU reference version
-------------------------------------------------
1. Backend is "ipc", not "nccl". NCCL cannot put two ranks of one
   communicator on the same device, so the trainer<->worker group cannot
   exist when both live on cuda:0. IPC passes torch CUDA IPC handles instead:
   the worker rebuilds the tensors and reads trainer GPU memory directly.

2. init_weight_sync is now almost nothing. IPC initialization is a no-op on
   both sides, so /get_world_size, /init_weight_transfer_engine,
   master_address/master_port/rank_offset/world_size and the
   ThreadPoolExecutor that existed only to overlap init with the NCCL
   rendezvous are all gone.

3. sync_policy_weights no longer builds update_info or POSTs /update_weights
   by hand. trainer_send_weights(mode="http") pickles the handles,
   base64-encodes them and POSTs /update_weights itself.

4. gpu_memory_utilization drops from 0.9 to ~0.35 and sleep mode is on, so
   the trainer and the engine take turns on the card instead of statically
   splitting 16 GB. Use the awake() context manager.

Note that colocating keeps TWO resident copies of the weights: the trainer's
and vLLM's. IPC avoids a third copy during transfer (it reads in place), it
does not merge the two.

Requirements
------------
* VLLM_ALLOW_INSECURE_SERIALIZATION=1 in BOTH processes: IPC handles cross
  the HTTP boundary as base64-encoded pickles. start_server() sets it for the
  server, init_weight_sync() sets it here. Keep the port on 127.0.0.1 -- a
  process that can POST to it gets a pickle deserialized inside the server.
* Trainer and server must see the same physical GPU as device 0.
* vLLM 0.19.1's serve CLI has no --swap-space (it only sized CPU-side swap
  anyway, which does nothing for a VRAM budget). Left out deliberately.
* Keep the policy in bfloat16 to match --dtype bfloat16. Handing fp32 master
  weights to a bf16 engine is asking for a dtype mismatch in load_weights.

Budget for allenai/OLMo-2-0425-1B on a 16 GB 4080 Super
-------------------------------------------------------
The "1B" is nominal: 100352-token vocab with tie_word_embeddings=false means
two 205M embedding matrices on top of 1.07B of blocks, so ~1.485B parameters
in total. In bf16 that is 2.97 GB per resident copy, and colocating keeps
two copies (trainer + vLLM).

Trainer side, per configuration:
    fp32 everything                      23.8 GB   impossible
    bf16 + AdamW, fp32 moments           17.8 GB   impossible
    bf16 + AdamW, bf16 moments           11.9 GB   fits, lossy moments
    bf16 + 8-bit AdamW                    8.9 GB   recommended
(weights + grads + optimizer moments, before activations)

TRAP: config.json says torch_dtype float32, so a bare from_pretrained gives
you fp32 weights and a 23.8 GB footprint. Pass torch_dtype=torch.bfloat16
explicitly; it also has to match the server's --dtype bfloat16.

KV cache: 16 layers x 16 kv_heads x 128 head_dim x 2 (K and V) x 2 bytes
= 128 KiB per token. There is no GQA here, which makes a token 8x more
expensive than on a comparable GQA model, so max_model_len is worth setting
to prompt+max_new rather than leaving it at the model's 4096.
    2 GB pool -> ~16k tokens      5 GB pool -> ~40k tokens

gpu_memory_utilization is a fraction of the WHOLE card fixed at startup, and
the engine has to fit beside the trainer at wake time, not at startup. With
8-bit AdamW the trainer holds ~5.9 GB while generating (grads freed), two
CUDA contexts cost ~1.3 GB between them, so the engine can have roughly
8 GB of 15.6 GiB usable: util ~0.5. With bf16 moments the trainer holds
~8.9 GB there, so drop util to ~0.35.

Start order matters: vLLM profiles free memory at startup, so bring the
server up BEFORE the policy and optimizer states exist.

Typical loop (call sites unchanged from the two-GPU version):

    server = VLLMServer(model_id=MODEL, gpu_memory_utilization=0.35)
    server.start()                                   # server first

    policy = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16).to("cuda:0")   # bf16, not fp32
    optimizer = ...                                  # then the trainer
    server.init_weight_sync("cuda:0")

    for step in range(num_steps):
        with server.awake():                 # engine resident on the GPU
            if step:
                server.sync_policy_weights(policy)
            batch = server.generate_completions(prompts, sampling_params)
        # engine asleep here: weights parked in host RAM, KV cache dropped,
        # so the backward pass gets the card to itself
        loss = compute_loss(policy, batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)        # free grads before sync
"""

import atexit
import contextlib
import json
import logging
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# /wake_up 接受的 tag，顺序无关
WAKE_TAGS = ("weights", "kv_cache")


@dataclass
class VLLMCompletion:
    text: str
    token_ids: list[int]
    finish_reason: str | None


@dataclass
class VLLMServer:
    model_id: str
    host: str = "127.0.0.1"
    port: int = 8000
    # Single card: both sides are device 0.
    gpu: int = 0
    seed: int = 0
    load_format: str = "auto"
    logging_level: str = "ERROR"

    # Sized for OLMo-2-1B bf16 (2.97 GB) + 8-bit AdamW on the trainer side.
    # Drop to ~0.35 if the optimizer keeps bf16 or fp32 moments instead.
    gpu_memory_utilization: float = 0.5

    # 128 KiB of KV per token on this model, so bound the context to what a
    # rollout actually needs (prompt + max_new_tokens) instead of its 4096.
    max_model_len: int | None = 1024
    max_num_seqs: int = 16

    # CUDA graphs cost a persistent pool of a few hundred MB. On 16 GB that
    # headroom usually beats the decode throughput.
    enforce_eager: bool = True

    enable_sleep_mode: bool = True
    # "disk": save_pretrained + /collective_rpc reload_weights. The only
    #         option on WSL2, where legacy CUDA IPC is unsupported by the
    #         platform (NVIDIA's CUDA-on-WSL guide lists it as not supported),
    #         and NCCL cannot put two ranks on one device.
    # "ipc":  CUDA IPC, same GPU, native Linux only.
    # "nccl": separate GPUs.
    weight_transfer_backend: str = "disk"
    # disk backend only: scratch directory that every sync overwrites and that
    # reload_weights is pointed at. It is created on demand -- nothing needs to
    # be downloaded into it, because save_pretrained writes both the weights
    # and the config. On WSL2 keep it inside the Linux filesystem (/home/...),
    # never under /mnt/c: a 3 GB write per step across the 9p mount is
    # unusable. /dev/shm/<name> is better still -- tmpfs, so the write stays in
    # host RAM and costs no SSD wear, at the price of ~3 GB of RAM.
    live_model_dir: str | None = None
    # Level 1 keeps the old weights in host RAM and reload_weights overwrites
    # them. Level 2 discards them, which frees more and needs no host RAM --
    # but then a wake WITHOUT a following reload leaves uninitialised weight
    # buffers and the engine generates garbage, so only use 2 if every rollout
    # syncs. Level 1 has no such trap.
    sleep_level: int = 1

    launch_server: bool = True
    startup_timeout: int = 600
    shutdown_timeout: int = 30

    _extra_args: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.base_url = f"http://{self.host}:{self.port}"
        self.process = None
        self.weight_sync_group = None     # NCCL path only
        self._ipc_ready = False
        self._disk_ready = False
        # Which parts of the engine currently hold GPU memory. A bool is not
        # enough: /wake_up takes tags, and the staged wake below brings the
        # weights back WITHOUT the KV pool so that a weight sync has room.
        self._awake_tags: set[str] = set(WAKE_TAGS)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self.launch_server:
            kill_existing_vllm_server(self.port)
            self.process = start_server(
                model_id=self.model_id,
                host=self.host,
                port=self.port,
                gpu=self.gpu,
                seed=self.seed,
                load_format=self.load_format,
                logging_level=self.logging_level,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                max_num_seqs=self.max_num_seqs,
                enforce_eager=self.enforce_eager,
                enable_sleep_mode=self.enable_sleep_mode,
                weight_transfer_backend=self.weight_transfer_backend,
                extra_args=self._extra_args,
            )
            atexit.register(self.stop)
        wait_for_server(self.base_url, self.process, self.startup_timeout)

    def stop(self) -> None:
        stop_server(self.process, timeout=self.shutdown_timeout)

    # -- sleep / wake ------------------------------------------------------

    def sleep(self, level: int = 1) -> None:
        """Release the GPU to the trainer.

        level=1 offloads weights to host RAM and drops the KV cache.
        level=2 discards the weights too: frees more, needs no host RAM, but
        every parameter must be resent before the next generate. We do send
        all of them each sync, so level=2 is viable; level=1 has more mileage.
        """
        if not self.enable_sleep_mode or not self._awake_tags:
            return
        _http_json("POST", f"{self.base_url}/sleep?level={level}", timeout=300)
        self._awake_tags.clear()

    def wake_up(self, tags: list[str] | None = None) -> None:
        """Bring back some or all of the engine's GPU memory.

        tags=None wakes everything. tags=["weights"] reallocates only the
        parameter buffers, leaving the KV pool unbuilt -- that is the state a
        weight sync wants, because the pool is the biggest single block and it
        is useless until generation starts.

        State is tracked per tag. With a single bool, a second partial wake
        would early-return and the KV pool would silently never be built.
        """
        if not self.enable_sleep_mode:
            return
        target = set(WAKE_TAGS) if tags is None else set(tags)
        unknown = target - set(WAKE_TAGS)
        if unknown:
            raise ValueError(f"Unknown wake tags {sorted(unknown)}; expected {list(WAKE_TAGS)}.")
        missing = target - self._awake_tags
        if not missing:
            return
        url = f"{self.base_url}/wake_up"
        if missing != set(WAKE_TAGS):
            url += "?" + "&".join(f"tags={tag}" for tag in sorted(missing))
        _http_json("POST", url, timeout=600)
        self._awake_tags |= missing

    def is_sleeping(self) -> bool:
        """Ask the server, rather than trusting the local flag."""
        response = _http_json("GET", f"{self.base_url}/is_sleeping", timeout=10)
        return bool(response.get("is_sleeping", False))

    @contextlib.contextmanager
    def awake(self, sleep_level: int | None = None):
        """Hold the whole engine on the GPU, then hand the card back.

        For the rollout path prefer staged_rollout(): waking the KV pool
        before the weight sync is what makes IPC handle creation run out of
        memory on a 16 GB card.
        """
        if sleep_level is None:
            sleep_level = self.sleep_level
        self.wake_up()
        try:
            yield self
        finally:
            self.sleep(sleep_level)

    @contextlib.contextmanager
    def staged_rollout(self, sleep_level: int | None = None):
        """Wake weights only, yield for the sync, then build the KV pool.

        The order matters on one GPU. Creating a CUDA IPC handle is a driver
        operation that needs a little free device memory of its own, so if the
        KV pool is already allocated when the trainer calls reduce_tensor, the
        card can be at exactly 0 bytes free and the handle creation fails with
        cudaErrorMemoryAllocation -- an OOM raised inside _share_cuda_(),
        nowhere near a tensor allocation.

        Usage:
            with server.staged_rollout() as stage:
                server.sync_policy_weights(policy)   # pool not built yet
                stage.open_kv_cache()                # now build it
                completions = server.generate_completions(...)
        """
        if sleep_level is None:
            sleep_level = self.sleep_level
        self.wake_up(tags=["weights"])

        class _Stage:
            def __init__(self, server: "VLLMServer") -> None:
                self._server = server

            def open_kv_cache(self) -> None:
                self._server.wake_up(tags=["kv_cache"])

        try:
            yield _Stage(self)
        finally:
            self.sleep(sleep_level)

    # -- weight sync -------------------------------------------------------

    def init_weight_sync(self, policy_device: str):
        """Prepare weight sync.

        For IPC this is nearly a no-op: there is no channel to open and no
        rendezvous to run. It only pins the CUDA device, sets the
        serialization flag, and checks the import resolves now rather than
        mid-training. Accepts a device string, same as the two-GPU version;
        a module is accepted too and its device is used.
        """
        if not isinstance(policy_device, str):
            policy_device = str(next(policy_device.parameters()).device)

        if self.weight_transfer_backend == "disk":
            if not self.live_model_dir:
                raise ValueError(
                    "The disk backend needs live_model_dir: a scratch path for "
                    "the weights, e.g. '/dev/shm/policy_live'."
                )
            Path(self.live_model_dir).mkdir(parents=True, exist_ok=True)
            self._disk_ready = True
            logger.info("Disk weight sync ready: %s", self.live_model_dir)
            return None

        if self.weight_transfer_backend == "nccl":
            self.weight_sync_group = init_weight_sync_nccl(self.base_url, policy_device)
            return self.weight_sync_group

        if self.weight_transfer_backend != "ipc":
            raise ValueError(
                f"Unsupported backend {self.weight_transfer_backend!r}; use "
                "'disk' (one GPU, works on WSL2), 'ipc' (one GPU, native Linux) "
                "or 'nccl' (separate GPUs)."
            )

        _check_allocator_compatible_with_ipc()
        device = torch.device(policy_device)
        if device.type != "cuda":
            raise RuntimeError(f"IPC transfer needs a CUDA policy device, got {policy_device}.")
        torch.cuda.set_device(device)
        _enable_insecure_serialization()
        _import_ipc_api()          # fail now, not at the first sync
        self._ipc_ready = True
        logger.info("CUDA-IPC weight transfer ready (no init handshake required).")
        return None

    def sync_policy_weights(self, policy: torch.nn.Module) -> None:
        if self.weight_transfer_backend == "disk":
            if not self._disk_ready:
                raise RuntimeError("Call init_weight_sync before sync_policy_weights.")
            if "weights" not in self._awake_tags:
                raise RuntimeError(
                    "Engine weight buffers are not allocated; wake them first "
                    "(server.wake_up(tags=['weights']) or staged_rollout())."
                )
            sync_policy_weights_disk(policy, self.base_url, self.live_model_dir)
            return

        if self.weight_transfer_backend == "nccl":
            if self.weight_sync_group is None:
                raise RuntimeError("Call init_weight_sync before sync_policy_weights.")
            sync_policy_weights_nccl(policy, self.base_url, self.weight_sync_group)
            return

        if not self._ipc_ready:
            raise RuntimeError("Call init_weight_sync before sync_policy_weights.")
        if "weights" not in self._awake_tags:
            raise RuntimeError(
                "Engine weights are not resident. IPC writes into the worker's "
                "parameter buffers, so wake them first: server.wake_up(tags=['weights'])."
            )
        sync_policy_weights_ipc(policy, self.base_url)

    # -- generation --------------------------------------------------------

    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]:
        missing = set(WAKE_TAGS) - self._awake_tags
        if missing:
            raise RuntimeError(
                f"Engine is not ready to generate (missing: {sorted(missing)}). "
                "Wake it fully, or call stage.open_kv_cache() after the sync."
            )
        return generate_completions(
            vllm_base_url=self.base_url,
            model_id=self.model_id,
            prompts=prompts,
            sampling_params=sampling_params,
            batch_size=batch_size,
        )


# -- HTTP ------------------------------------------------------------------


def _http_json(method: str, url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"{method} {url} failed: {error.code} {detail}") from error
    if not body:
        return {}
    return json.loads(body)


def _enable_insecure_serialization() -> None:
    if os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") != "1":
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        logger.warning(
            "Set VLLM_ALLOW_INSECURE_SERIALIZATION=1 in this process: IPC "
            "handles are pickled over HTTP. Keep the vLLM port on localhost."
        )


def _check_allocator_compatible_with_ipc() -> None:
    """expandable_segments 和 CUDA IPC 不兼容，提前拦住。

    PyTorch 的 expandable_segments 走的是虚拟内存 API(cuMemCreate/cuMemMap)，
    而 cudaIpcGetMemHandle 只认 cudaMalloc 出来的分配，两者凑一起 reduce_tensor
    会失败。值得专门检查，是因为 PyTorch 自己的 OOM 报错里会建议你打开
    expandable_segments —— 在 colocate + IPC 的场景下这个建议是错的。
    """
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        value = os.environ.get(name, "")
        if "expandable_segments:true" in value.lower().replace(" ", ""):
            raise RuntimeError(
                f"{name} 里开了 expandable_segments:True，它和 CUDA IPC 权重同步不兼容"
                "(cudaIpcGetMemHandle 不支持虚拟内存 API 的分配)。"
                "请去掉这个设置；PyTorch OOM 消息里的那条建议在这个场景下不适用。"
            )


def _import_ipc_api():
    from vllm.distributed.weight_transfer.ipc_engine import (
        IPCTrainerSendWeightsArgs,
        IPCWeightTransferEngine,
    )

    return IPCTrainerSendWeightsArgs, IPCWeightTransferEngine


# -- server process --------------------------------------------------------


def kill_existing_vllm_server(port: int) -> None:
    pattern = f"vllm serve .* --port {port}"
    try:
        result = subprocess.run(["pkill", "-TERM", "-f", pattern], check=False)
        if result.returncode == 0:
            time.sleep(2)
            subprocess.run(["pkill", "-KILL", "-f", pattern], check=False)
    except FileNotFoundError:
        pass


def start_server(
    model_id: str,
    host: str,
    port: int,
    gpu: int,
    seed: int,
    load_format: str,
    logging_level: str,
    gpu_memory_utilization: float = 0.5,
    max_model_len: int | None = 1024,
    max_num_seqs: int = 16,
    enforce_eager: bool = True,
    enable_sleep_mode: bool = True,
    weight_transfer_backend: str = "disk",
    extra_args: list[str] | None = None,
) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["VLLM_LOGGING_LEVEL"] = logging_level
    if weight_transfer_backend == "ipc":
        # Only the ipc backend ships pickles over HTTP. The disk backend does
        # not, so it does not need this and is the safer of the two.
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    # The disk backend needs nothing special at startup: reload_weights takes
    # a weights_path, so the engine starts from model_id as usual and we point
    # each reload at the directory we just wrote.
    command = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--seed",
        str(seed),
        "--tensor-parallel-size",
        "1",
        "--max-num-seqs",
        str(max_num_seqs),
        "--load-format",
        load_format,
    ]
    if weight_transfer_backend in ("ipc", "nccl"):
        # Only vLLM's own transfer engines need this; the disk backend goes
        # through /collective_rpc instead.
        command += ["--weight-transfer-config", json.dumps({"backend": weight_transfer_backend})]
    if max_model_len is not None:
        command += ["--max-model-len", str(max_model_len)]
    if enforce_eager:
        command += ["--enforce-eager"]
    if enable_sleep_mode:
        command += ["--enable-sleep-mode"]
    if extra_args:
        command += list(extra_args)

    logger.info("Starting vLLM server: %s", " ".join(command))
    return subprocess.Popen(command, env=env, start_new_session=True)


def wait_for_server(base_url: str, process: subprocess.Popen | None, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {process.returncode}.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"Timed out waiting for vLLM server at {base_url}.")


def stop_server(process: subprocess.Popen | None, timeout: int = 30) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


# -- completions (unchanged) ----------------------------------------------


def generate_completions(
    vllm_base_url: str,
    model_id: str,
    prompts: list[str],
    sampling_params: dict,
    batch_size: int | None = None,
) -> list[VLLMCompletion]:
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    prompt_batches = [prompts]
    if batch_size is not None:
        prompt_batches = [prompts[start : start + batch_size] for start in range(0, len(prompts), batch_size)]

    completions = []
    for prompt_batch in prompt_batches:
        payload = {
            "model": model_id,
            "prompt": prompt_batch,
            "temperature": sampling_params["temperature"],
            "max_tokens": sampling_params["max_tokens"],
            "n": sampling_params["n"],
            "seed": sampling_params["seed"],
            "return_token_ids": True,
        }
        if sampling_params.get("stop") is not None:
            payload["stop"] = sampling_params["stop"]
            payload["include_stop_str_in_output"] = sampling_params.get("include_stop_str_in_output", False)

        response = _http_json("POST", f"{vllm_base_url}/v1/completions", payload, timeout=3600)
        choices = sorted(response["choices"], key=lambda choice: choice["index"])
        completions.extend(
            VLLMCompletion(
                text=choice["text"],
                token_ids=choice.get("token_ids") or [],
                finish_reason=choice.get("finish_reason"),
            )
            for choice in choices
        )
    return completions


# -- Disk weight sync (works on WSL2) ------------------------------------


_WEIGHT_FILE_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "*.bin",
    "*.bin.index.json",
)


def _overwrite_policy_dir(policy: torch.nn.Module, live_dir: str) -> None:
    """Write current policy weights over live_dir, clearing stale shards first.

    Clearing matters: the published OLMo-2 checkpoint is fp32 and may be
    sharded across several safetensors files with an index, while saving a
    bf16 policy produces a single smaller file. A leftover index pointing at
    shards that no longer exist makes the loader fail, or worse, load a
    mixture of old and new weights.
    """
    target = Path(live_dir)
    for pattern in _WEIGHT_FILE_PATTERNS:
        for stale in target.glob(pattern):
            stale.unlink()
    policy.save_pretrained(target, safe_serialization=True)


def sync_policy_weights_disk(policy: torch.nn.Module, vllm_base_url: str, live_dir: str) -> None:
    """Push policy weights by writing them out and reloading them in place.

    Slower than CUDA IPC -- the weights go GPU -> host -> disk -> GPU instead
    of GPU -> GPU -- but it is the only route on WSL2, where the platform does
    not implement legacy CUDA IPC.

    The engine must already have its weight buffers allocated (wake_up with
    the "weights" tag), since reload_weights loads in place.
    """
    _overwrite_policy_dir(policy, live_dir)

    _http_json("POST", f"{vllm_base_url}/pause", timeout=60)
    try:
        # /collective_rpc only forwards string args and kwargs, so a path is
        # exactly what fits. is_checkpoint_format defaults to True, which is
        # what save_pretrained produces, so it is left alone.
        _http_json(
            "POST",
            f"{vllm_base_url}/collective_rpc",
            {"method": "reload_weights", "kwargs": {"weights_path": str(live_dir)}},
            timeout=600,
        )
    except Exception:
        logger.exception(
            "reload_weights failed; engine left paused and possibly holding "
            "half-loaded weights. Do not generate before a successful retry."
        )
        raise
    _http_json("POST", f"{vllm_base_url}/reset_prefix_cache", timeout=60)
    _http_json("POST", f"{vllm_base_url}/resume", timeout=60)


# -- IPC weight sync (single GPU, native Linux only) ----------------------


def sync_policy_weights_ipc(policy: torch.nn.Module, vllm_base_url: str) -> None:
    """Copy policy weights into vLLM and invalidate caches derived from old weights.

    trainer_send_weights builds the IPC handles, pickles and base64-encodes
    them and POSTs /update_weights itself, so there is nothing to overlap
    with a ThreadPoolExecutor and no update_info to assemble by hand.
    """
    IPCTrainerSendWeightsArgs, IPCWeightTransferEngine = _import_ipc_api()

    torch.cuda.set_device(next(policy.parameters()).device)
    _http_json("POST", f"{vllm_base_url}/pause", timeout=60)
    try:
        IPCWeightTransferEngine.trainer_send_weights(
            iterator=policy.named_parameters(),
            trainer_args=IPCTrainerSendWeightsArgs(
                mode="http",
                url=vllm_base_url,
            ),
        )
    except Exception:
        # A failed update can leave the engine mid-reload while /health still
        # returns 200, so do not resume into a half-loaded model. Retry the
        # whole sync before generating again.
        logger.exception(
            "trainer_send_weights failed; engine left paused and possibly "
            "mid-reload. Retry sync_policy_weights before generating."
        )
        raise
    _http_json("POST", f"{vllm_base_url}/reset_prefix_cache", timeout=60)
    _http_json("POST", f"{vllm_base_url}/resume", timeout=60)


# -- NCCL weight sync (kept for an actual two-GPU box) --------------------


def init_weight_sync_nccl(vllm_base_url: str, policy_device: str):
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine
    from vllm.utils.network_utils import get_ip, get_open_port

    inference_world_size = _http_json("GET", f"{vllm_base_url}/get_world_size", timeout=10)["world_size"]
    world_size = inference_world_size + 1
    master_address = get_ip()
    master_port = get_open_port()
    init_info = {
        "master_address": master_address,
        "master_port": master_port,
        "rank_offset": 1,
        "world_size": world_size,
    }

    torch.cuda.set_device(torch.device(policy_device))
    with ThreadPoolExecutor(max_workers=1) as executor:
        init_future = executor.submit(
            _http_json,
            "POST",
            f"{vllm_base_url}/init_weight_transfer_engine",
            {"init_info": init_info},
            60,
        )
        weight_sync_group = NCCLWeightTransferEngine.trainer_init(
            {
                "master_address": master_address,
                "master_port": master_port,
                "world_size": world_size,
            }
        )
        init_future.result()

    return weight_sync_group


def sync_policy_weights_nccl(policy: torch.nn.Module, vllm_base_url: str, weight_sync_group) -> None:
    from vllm.distributed.weight_transfer.nccl_engine import (
        NCCLTrainerSendWeightsArgs,
        NCCLWeightTransferEngine,
    )

    weights = list(policy.named_parameters())
    update_info = {
        "names": [name for name, _ in weights],
        "dtype_names": [str(tensor.dtype).split(".")[-1] for _, tensor in weights],
        "shapes": [list(tensor.shape) for _, tensor in weights],
        "packed": True,
    }

    torch.cuda.set_device(next(policy.parameters()).device)
    _http_json("POST", f"{vllm_base_url}/pause", timeout=60)
    with ThreadPoolExecutor(max_workers=1) as executor:
        update_future = executor.submit(
            _http_json,
            "POST",
            f"{vllm_base_url}/update_weights",
            {"update_info": update_info},
            300,
        )
        NCCLWeightTransferEngine.trainer_send_weights(
            iterator=iter(weights),
            trainer_args=NCCLTrainerSendWeightsArgs(
                group=weight_sync_group,
                packed=True,
            ),
        )
        update_future.result()
    _http_json("POST", f"{vllm_base_url}/reset_prefix_cache", timeout=60)
    _http_json("POST", f"{vllm_base_url}/resume", timeout=60)
