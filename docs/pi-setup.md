# Raspberry Pi 5 and Coral USB Accelerator setup

The run host. Training and compilation happen elsewhere, see ADR 0003.

## Why pycoral is not used

`pycoral` publishes no aarch64 wheels and was last released against TensorFlow
2.5 and Python 3.9. It is not needed. The Edge TPU delegate is a shared library
that plain TFLite can load, so the runtime is `tflite-runtime` plus
`libedgetpu.so.1` and nothing else.

Wheel availability on PyPI, checked 2026-08-30:

| package | aarch64 wheels |
|---|---|
| `pycoral` | none |
| `tflite-runtime` 2.14.0 | cp38, cp39, cp310, cp311 |
| `ai-edge-litert` 2.2.0 | cp310 through cp314 |

## OS

Raspberry Pi OS **Bookworm, 64-bit**. Bookworm ships Python 3.11, which
`tflite-runtime` 2.14.0 covers.

Trixie ships Python 3.13, which forces `ai-edge-litert`. LiteRT is far newer
than the TFLite ABI `libedgetpu` was built against, so it is the fallback rather
than the starting point.

## Power

A **powered USB 3 hub with its own supply** is required, not optional.

Each accelerator peaks near 900mA. A Pi 5 caps total USB current at 600mA unless
it detects a 5A-capable supply, and allows roughly 1.6A shared across all ports
even with the official 27W supply. Two accelerators at peak exceed that, and the
failure mode is a brownout mid-benchmark rather than a clean error.

What to look for in a hub: an external DC adapter rather than bus power, USB 3.0
or 3.1 gen1 at 5Gbps, and a per-port current rating near 1A. Avoid hubs that
share one 2A supply across seven ports. Per-port power switches are convenient,
because power-cycling a port resets the accelerator's enumeration state.

Raise the Pi's own limit as well:

    echo 'usb_max_current_enable=1' | sudo tee -a /boot/firmware/config.txt

Use the blue USB 3 ports. A USB 2 port costs most of the bandwidth silently.
Fit the Active Cooler; the Pi 5 wants it regardless and the accelerators radiate
onto the board.

## Runtime

    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
      | sudo gpg --dearmor -o /usr/share/keyrings/coral-edgetpu.gpg

    echo "deb [signed-by=/usr/share/keyrings/coral-edgetpu.gpg] https://packages.cloud.google.com/apt coral-edgetpu-stable main" \
      | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list

    sudo apt-get update && sudo apt-get install -y libedgetpu1-std

Install `libedgetpu1-std`, not `-max`. The overclocked build runs the USB
accelerator hot enough to thermally throttle under a sustained streaming duty
cycle, which would corrupt every latency measurement in M0b.

No gasket or DKMS kernel driver is needed. That applies to the PCIe modules only.

Log out and back in so `plugdev` membership applies, then unplug and replug the
accelerators so the new udev rule takes effect.

## Python

    python3 -m venv ~/.venvs/coral
    ~/.venvs/coral/bin/pip install tflite-runtime==2.14.0 numpy

Each accelerator is addressed by index:

```python
from tflite_runtime.interpreter import Interpreter, load_delegate

interpreter = Interpreter(
    "model_edgetpu.tflite",
    experimental_delegates=[load_delegate("libedgetpu.so.1", {"device": "usb:0"})],
)
```

## Verify

    make verify-devices

Checks that two accelerators enumerate, that `libedgetpu` is present, and that
the delegate loads independently on `usb:0` and `usb:1`.

The USB id changes after first use. Cold, the accelerator enumerates as
`1a6e:089a` (Global Unichip). After its first inference it re-enumerates as
`18d1:9302` (Google). Both are healthy and the check accepts either.

## Untested

Nothing on this page has been run. It is derived from package metadata and
documentation, and the ABI compatibility between `libedgetpu.so.1` and
`tflite-runtime` 2.14 is the most likely thing to break. If the delegate fails
to load, try `ai-edge-litert` 2.2.0, or the community `libedgetpu` builds that
are compiled against newer TFLite.
