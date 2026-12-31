#!/usr/bin/env bash
# m5flash_llama_tp4.sh — Launch Mistral 5 Flash (422B MXFP4) TP=4 on sovereign-llama-cpp-flash-tp4
# (adaptive_v15..v19 + NCCL 2.30.7 RoCE ring) inside the `m5flash` Docker container so dashb0ard,
# mistral5-flash-tap.service (:8596 -> :8540), pi:8681 LB, and Unload Flash <-> Load DeepSeek-V4.1-Flash-1214
# stay 100% compatible.
#
# Usage: ./m5flash_llama_tp4.sh {start|stop|status|logs [host]}
set -uo pipefail

NAME="${NAME:-m5flash}"
PORT="${PORT:-8540}"
MASTER="${ROCE_IP:-<roce-ip>}"
MASTER_PORT="${MASTER_PORT:-29581}"
SERVED="${SERVED:-mistral-5-flash}"
IMAGE="${IMAGE:-vllm/vllm-openai:mistral5-nano}"
BIN_DIR="$HOME/sovereign-llama-cpp-flash-tp4/build.flash_tp4/bin"
GGUF_DIR="$HOME/models/NemoChonk-Flash-422B-TP4-GGUF"
NCCL_SO="$HOME/nccl-2.30.7/libnccl.so.2.30.7"
LOCAL_HOST="$(hostname -s)"

# Ring order: dgx1 (r0) <-> dgx4 (r1) <-> dgx3 (r2) <-> dgx2 (r3) <-> dgx1
NODES=(
  "0 dgx1 ${ROCE_IP:-<roce-ip>} enp1s0f0np0"
  "1 dgx4 ${ROCE_IP:-<roce-ip>} enp1s0f1np1"
  "2 dgx3 ${ROCE_IP:-<roce-ip>} enp1s0f1np1"
  "3 dgx2 ${ROCE_IP:-<roce-ip>} enp1s0f0np0"
)

run_on() {
  local host="$1"; shift
  if [ "$host" = "$LOCAL_HOST" ] || [ "$host" = "dgx1" ]; then
    bash -lc "$*"
  else
    ssh -o ConnectTimeout=5 "$host" "$*"
  fi
}

docker_env() {
  local rank="$1"
  cat <<ENDENV
--gpus all --network host --ipc host --shm-size 16g
--device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1
--log-opt max-size=100m --log-opt max-file=3
-v $BIN_DIR:/opt/llama:ro
-v $GGUF_DIR:/gguf:ro
-v $NCCL_SO:/usr/lib/aarch64-linux-gnu/libnccl.so.2:ro
-v /usr/share/fonts:/usr/share/fonts:ro
-e LD_LIBRARY_PATH=/opt/llama:/usr/lib/aarch64-linux-gnu
-e CUDA_MPS_PIPE_DIRECTORY=/tmp/nomps
-e LLAMA_TP_SIZE=4 -e LLAMA_TP_RANK=$rank
-e LLAMA_TP_MASTER_ADDR=$MASTER -e LLAMA_TP_MASTER_PORT=$MASTER_PORT
-e LLAMA_NCCL_PATH=/usr/lib/aarch64-linux-gnu/libnccl.so.2
-e NCCL_SOCKET_IFNAME=enp1s0f
-e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
-e NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1
-e NCCL_SWITCHLESS_RING_ONLY=1 -e NCCL_ALGO=Ring -e NCCL_SKIP_TREE_CONNECT=1
-e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_MERGE_NICS=0
-e NCCL_CROSS_NIC=1 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4
-e NCCL_P2P_LEVEL=SYS -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_PROTO=^LL128
-e NCCL_CUMEM_ENABLE=0 -e NCCL_BUFFSIZE=1048576 -e NCCL_LL128_BUFFSIZE=262144
-e LLAMA_TP_AR_BF16=1
-e SM121_BF16_PACK12=1
-e GGML_CUDA_GB10_MXFP4_ID_MIN_NCOLS=3
-e GGML_CUDA_DISABLE_GRAPHS=0
-e SM121_BF16_PACK12_TC_MIN_M=3
-e LLAMA_SPEC_ADAPTIVE=1
-e LLAMA_SPEC_MTP_C1=3 -e LLAMA_SPEC_MTP_C2=3 -e LLAMA_SPEC_MTP_C3=3 -e LLAMA_SPEC_MTP_C4=3 -e LLAMA_SPEC_MTP_C8=2
-e LLAMA_SPEC_SUFFIX_C1=15 -e LLAMA_SPEC_SUFFIX_C2=2 -e LLAMA_SPEC_SUFFIX_C3=2 -e LLAMA_SPEC_SUFFIX_C4=2 -e LLAMA_SPEC_SUFFIX_C8=2
-e LLAMA_SPEC_DRAFT_MATCH_FILTERS=1 -e LLAMA_SPEC_DRAFT_TOP_K=16
-e LLAMA_MTP_DRAFT_KV_SINKS=8192
-e LLAMA_MTP_DRAFT_KV_WINDOW=65536 -e LLAMA_MTP_DRAFT_KV_WINDOW_C2=32768 -e LLAMA_MTP_DRAFT_KV_WINDOW_C4=16384
-e LLAMA_MIXED_PREFILL_TARGET_MS=160 -e LLAMA_MIXED_PREFILL_CHUNK=128
-e LLAMA_MIXED_DECODE_DUTY_PCT=86 -e LLAMA_MIXED_BURST_DECODE_DUTY_PCT=88 -e LLAMA_MIXED_HEAVY_DECODE_DUTY_PCT=85
-e LLAMA_MIXED_HEAVY_BACKLOG_TOKS=65536
-e LLAMA_GRAPH_RESERVE_MAX_KV_ROWS=262144
ENDENV
}

case "${1:-}" in
  start)
    for n in "${NODES[@]}"; do set -- $n
      rank="$1"; host="$2"
      worker_env=""
      mmproj_arg=""; [ "$rank" != "0" ] && worker_env="-e LLAMA_TP_WORKER=1" || mmproj_arg="--mmproj /gguf/mmproj-NemoChonk-Flash-422B-BF16.gguf"
      run_on "$host" "
        docker rm -f $NAME >/dev/null 2>&1 || true
        sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory' >/dev/null 2>&1 || true
        docker run -d --name $NAME $(docker_env "$rank" | tr "\n" " ") $worker_env \
          --entrypoint /opt/llama/llama-server $IMAGE \
          -m /gguf/m5flash-tp4-r${rank}.gguf \
          -md /gguf/m5flash-tp4-r${rank}-mtp.gguf $mmproj_arg \
          --alias $SERVED --host 0.0.0.0 --port $PORT \
          -ngl 999 -ngld 999 --flash-attn on --fit off --load-mode dio \
          -c 2097152 -np 8 --kv-unified --kv-unified-per-slot 262144 --kv-unified-preempt \
          -ctk f8_e4m3 -ctv f8_e4m3 -ctkd f16 -ctvd f16 \
          -b 4096 -ub 2048 --cache-ram 0 --ctx-checkpoints 0 \
          --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic \
          --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --repeat-penalty 1.0 \
          --jinja --reasoning-format deepseek --metrics --slots
      " && echo "started llama TP4 rank $rank on $host" &
    done; wait ;;
  stop)
    for n in "${NODES[@]}"; do set -- $n
      run_on "$2" "docker rm -f $NAME >/dev/null 2>&1; echo stopped $2" &
    done; wait ;;
  status)
    for n in "${NODES[@]}"; do set -- $n
      run_on "$2" "printf \"%s: %s  MemAvail=%dGiB\n\" $2 \"\$(docker inspect -f \"{{.State.Status}}\" $NAME 2>/dev/null || echo down)\" \$(awk \"/MemAvailable/{print int(\\\$2/1048576)}\" /proc/meminfo)"
    done ;;
  logs)
    run_on "${2:-dgx1}" "docker logs --tail 80 $NAME 2>&1" ;;
  *)
    echo "Usage: $0 {start|stop|status|logs [host]}" >&2; exit 2 ;;
esac
