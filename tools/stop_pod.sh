#!/usr/bin/env bash
# Stops the pod this runs on, so a finished job does not bill until someone notices.
#
# Written after a pod sat idle for 50.8 hours, which cost about $25 against the
# $1.86 of training that preceded it. Stopping keeps the pod and its disk;
# deleting is left to a person, because a pod's /workspace does not survive it.
#
# Needs RUNPOD_API_KEY in the environment. runpodctl reads it directly; without
# it the CLI has no credentials and this exits non-zero rather than pretending.
set -euo pipefail

# The pod image exports RUNPOD_POD_ID and RUNPOD_API_KEY here, and only
# interactive shells read it. Training is usually started over ssh, which is not
# one, so without this the pod cannot name itself and never stops.
# shellcheck disable=SC1091
[ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ] && . /etc/rp_environment

: "${RUNPOD_POD_ID:?not running on a pod: RUNPOD_POD_ID is unset}"

if ! command -v runpodctl >/dev/null; then
  echo "runpodctl is not installed. Install it with:" >&2
  echo "  curl -sSL https://cli.runpod.net | bash" >&2
  exit 1
fi

if [ -z "${RUNPOD_API_KEY:-}" ]; then
  echo "RUNPOD_API_KEY is unset, so this pod cannot stop itself." >&2
  echo "Create a key at https://console.runpod.io/user/settings and export it before training." >&2
  exit 1
fi

echo "stopping pod $RUNPOD_POD_ID"
runpodctl pod stop "$RUNPOD_POD_ID"
