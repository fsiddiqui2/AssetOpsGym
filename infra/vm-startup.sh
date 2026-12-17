#!/bin/bash
# GCE startup script: runs as root on every boot.
md=http://metadata.google.internal/computeMetadata/v1
attr() {
  curl -sfH Metadata-Flavor:Google \
    "$md/instance/attributes/$1"
}
attr serve-sh > /opt/serve.sh
chmod +x /opt/serve.sh
attr hf-serve > /opt/hf_serve.py || rm -f /opt/hf_serve.py
# serve-env: KEY=value lines for serve.sh; serve-args: one
# `vllm serve` argument per line. Both may be absent.
attr serve-env > /opt/serve.env || : > /opt/serve.env
mapfile -t args < <(attr serve-args)
# flashinfer JIT-compiles its kernels; the image has no g++
command -v g++ >/dev/null || apt-get install -y -qq \
  -o DPkg::Lock::Timeout=600 g++
# retries until the first-boot driver install has finished;
# run again (gcp.sh serve), it replaces the running server
systemctl stop vllm 2>/dev/null
systemctl reset-failed vllm 2>/dev/null
if grep -qx 'SERVER_MODE=none' /opt/serve.env; then
  command -v uv >/dev/null ||
    curl -LsSf https://astral.sh/uv/install.sh |
      UV_INSTALL_DIR=/usr/local/bin sh
else
  systemd-run --unit=vllm --setenv=HOME=/root \
    -p EnvironmentFile=/opt/serve.env \
    -p Restart=on-failure -p RestartSec=30 \
    /opt/serve.sh "${args[@]}"
fi
systemctl is-active -q idle-off && exit 0
# power off after 60 min with GPU < 5% and no ssh session
systemd-run --unit=idle-off bash -c '
idle=0
while sleep 60; do
  u=$(nvidia-smi --query-gpu=utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ "${u:-0}" -lt 5 ] && ! who | grep -q pts; then
    idle=$((idle+1)); else idle=0; fi
  [ $idle -ge 60 ] && poweroff
done'
