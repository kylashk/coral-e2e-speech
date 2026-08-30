"""Converts every probe to a fully INT8 TFLite model ready for the Edge TPU compiler.

Two things can go wrong before the compiler is ever reached, and they mean
different things. A probe that will not quantise is a TFLite limitation. A probe
that quantises into different operations than intended is a converter rewrite,
and its compiler result would be answering the wrong question. Both are recorded.
"""

import json
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.probes import all_probes

OUT_DIR = pathlib.Path("build/probes")
MANIFEST = pathlib.Path("results/probe_manifest.json")


def convert(fn, shape: tuple) -> bytes:
    wrapped = tf.function(fn).get_concrete_function(tf.TensorSpec(shape, tf.float32))
    converter = tf.lite.TFLiteConverter.from_concrete_functions([wrapped])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    rng = np.random.default_rng(0)
    converter.representative_dataset = lambda: (
        [rng.uniform(-1.0, 1.0, shape).astype(np.float32)] for _ in range(32)
    )
    return converter.convert()


def ops_in(model: bytes) -> list[str]:
    interpreter = tf.lite.Interpreter(model_content=model)
    return sorted({d["op_name"] for d in interpreter._get_ops_details()})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(exist_ok=True)

    manifest = []
    for name, (fn, shape) in sorted(all_probes().items()):
        entry = {"name": name, "input_shape": list(shape)}
        try:
            model = convert(fn, shape)
        except Exception as err:
            lines = [line.strip() for line in str(err).splitlines() if line.strip()]
            entry.update(status="quantize_failed", error=" | ".join(lines[-2:])[:400])
            print(f"  {name:<28} QUANTIZE FAILED")
        else:
            path = OUT_DIR / f"{name}.tflite"
            path.write_bytes(model)
            entry.update(status="built", bytes=len(model), ops=ops_in(model))
            print(f"  {name:<28} {len(model):>7} B  {','.join(entry['ops'])}")
        manifest.append(entry)

    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    built = sum(e["status"] == "built" for e in manifest)
    print(f"\n{built}/{len(manifest)} probes built into {OUT_DIR}")


if __name__ == "__main__":
    main()
