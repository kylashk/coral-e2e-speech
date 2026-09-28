#!/usr/bin/env bash
# Prepares a bare GPU pod: environment, corpus, memory-mapped audio. No training.
#
# A pod's /workspace is its own volume disk unless a network volume is attached,
# so it dies with the pod and nothing here assumes anything survived. Training
# is launched separately, because chaining it here put the stop-the-pod trap on
# the same shell and fired it when the run crashed in its first seconds.
#
#   CORPUS=ljspeech ./tools/setup_pod.sh
#   CORPUS=librispeech ./tools/setup_pod.sh
#   CORPUS=distil ./tools/setup_pod.sh
set -euo pipefail

cd "$(dirname "$0")/.."

CORPUS=${CORPUS:-ljspeech}

command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: dilated convolutions have no CPU gradient, so training needs a GPU" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 40 ] || { echo "only ${free_gb}GB free; a corpus and its memmap need about 30GB" >&2; exit 1; }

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

echo "== data: $CORPUS =="
# LibriSpeech is 6GB to download and 11.6GB of memmap, so fetching it for an
# LJSpeech run costs fifteen minutes and buys nothing.
case "$CORPUS" in
  librispeech)
    for subset in train-clean-100 dev-clean; do
      .venv/bin/python tools/fetch_librispeech.py "$subset"
      [ -f "data/librispeech/$subset.audio.i16" ] || .venv/bin/python tools/precompute_audio.py --subset "$subset" --workers 16
    done
    ;;
  ljspeech)
    .venv/bin/python tools/fetch_ljspeech.py --workers 16
    for subset in ljspeech-train ljspeech-dev; do
      [ -f "data/ljspeech/$subset.audio.i16" ] || .venv/bin/python tools/precompute_audio.py --subset "$subset" --workers 16
    done
    ;;
  distil)
    # Synthesised where the teacher runs and uploaded (tools/distil_inflect.py),
    # so there is nothing to fetch. The text-to-mel trainer reads the wavs; the
    # vocoder trainer reads crops from the memmap.
    for subset in distil-train distil-dev; do
      [ -f "data/distil/$subset.jsonl" ] || { echo "data/distil/$subset.jsonl missing: upload the corpus first" >&2; exit 1; }
      [ -f "data/distil/$subset.audio.i16" ] || .venv/bin/python tools/precompute_audio.py --subset "$subset" --workers 16
    done
    ;;
  *) echo "unknown CORPUS: $CORPUS (expected librispeech, ljspeech or distil)" >&2; exit 2 ;;
esac

echo
echo "ready. To train the spectral vocoder:"
echo "  .venv/bin/python tools/train_spectral.py --config wide --steps 50000"
