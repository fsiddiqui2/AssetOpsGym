#!/bin/bash
# GCE startup script: runs as root on every boot.
md=http://metadata.google.internal/computeMetadata/v1
curl -sfH Metadata-Flavor:Google \
  $md/instance/attributes/serve-sh > /opt/serve.sh
chmod +x /opt/serve.sh
# the model gcp.sh was given (MODEL), or serve.sh's default
model=$(curl -sfH Metadata-Flavor:Google \
  $md/instance/attributes/model)
# flashinfer JIT-compiles its kernels; the image has no g++
command -v g++ >/dev/null || apt-get install -y -qq \
  -o DPkg::Lock::Timeout=600 g++
# retries until the first-boot driver install has finished
# FlashInfer's JIT sampler does not compile against this image's
# CUDA (as on Insomnia); vLLM's own sampler gives the same output
systemd-run --unit=vllm --setenv=HOME=/root \
  --setenv=VLLM_USE_FLASHINFER_SAMPLER=0 \
  ${model:+--setenv=MODEL=$model} \
  -p Restart=on-failure -p RestartSec=30 /opt/serve.sh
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
