#!/usr/bin/env bash
# Takes a bare GPU pod from nothing to adversarial vocoder training.
#
# A pod's /workspace is its own volume disk unless a network volume is attached,
# so it dies with the pod. Nothing here assumes anything survived: it installs
# the environment, downloads LibriSpeech and rebuilds the memory-mapped audio
# the crop sampler reads. Only the warm-start checkpoint has to be copied from
# the machine that holds it, and the script stops and tells you how if it is
# missing.
#
#   ./tools/setup_pod.sh                     prepare only, print the command
#   ./tools/setup_pod.sh --train             prepare, then train
#   ./tools/setup_pod.sh --train --stop-when-done   and stop the pod afterwards
set -euo pipefail

cd "$(dirname "$0")/.."

WARM_START=${WARM_START:-checkpoints/vocoder/mulaw/best/ckpt-221}
OUT=${OUT:-build/train_vocoder_gan}
STEPS=${STEPS:-100000}
LR=${LR:-1e-4}
TRAIN=0
STOP_WHEN_DONE=0
for argument in "$@"; do
  case "$argument" in
    --train) TRAIN=1 ;;
    --stop-when-done) STOP_WHEN_DONE=1 ;;
    *) echo "unknown argument: $argument" >&2; exit 2 ;;
  esac
done

command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: dilated convolutions have no CPU gradient, so training needs a GPU" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 40 ] || { echo "only ${free_gb}GB free; LibriSpeech and its memmap need about 30GB" >&2; exit 1; }

echo "== environment =="
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
# The pod images ship CUDA for PyTorch, which is a different version from the
# one TensorFlow 2.16 links against, so a plain install reports no GPU and
# trains on the CPU, where dilated convolutions have no gradient at all. The
# and-cuda extra brings TensorFlow's own CUDA libraries as pip wheels. It is
# not in requirements.txt because those wheels are Linux only and the Mac and
# the Pi share that file.
.venv/bin/pip install --quiet "tensorflow[and-cuda]==2.16.2"
.venv/bin/python - <<'PYTHON'
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print(f"tensorflow {tf.__version__}, GPUs: {gpus}")
assert gpus, "TensorFlow cannot see the GPU; training would silently fall back to a CPU with no dilated-convolution gradient"
PYTHON

echo "== data =="
# Both subsets: train-clean-100 to train on, dev-clean for the evaluation crops
# and the samples written beside every checkpoint.
for subset in train-clean-100 dev-clean; do
  .venv/bin/python tools/fetch_librispeech.py "$subset"
  [ -f "data/librispeech/$subset.audio.i16" ] || .venv/bin/python tools/precompute_audio.py --subset "$subset"
done

echo "== warm start =="
if [ ! -f "$WARM_START.index" ]; then
  cat >&2 <<EOF
missing $WARM_START

It is not downloadable: it is the 200,000-step mu-law generator. Copy it from
the machine that has it, then run this again:

  rsync -av --rsync-path="mkdir -p $(dirname "$WARM_START") && rsync" \\
    checkpoints/vocoder/mulaw/best/ \\
    <this pod>:$PWD/$(dirname "$WARM_START")/
EOF
  exit 1
fi
echo "  $WARM_START present"

TRAIN_COMMAND=(.venv/bin/python tools/train_vocoder.py
  --config wide_mulaw --adversarial --warm-start "$WARM_START"
  --steps "$STEPS" --lr "$LR" --out "$OUT" --eval-every 5000)

if [ "$TRAIN" = 0 ]; then
  echo
  echo "ready. To train:"
  printf '  %s\n' "${TRAIN_COMMAND[*]}"
  exit 0
fi

echo "== training =="
if [ "$STOP_WHEN_DONE" = 1 ]; then
  # Stop on the way out whether training succeeded or not: a crashed run that
  # leaves the pod up costs the same as a finished one that does.
  trap './tools/stop_pod.sh || true' EXIT
fi
"${TRAIN_COMMAND[@]}"
