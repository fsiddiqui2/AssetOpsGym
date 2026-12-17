#!/usr/bin/env bash
# One GPU VM serving vLLM, in your current gcloud project.
#   infra/gcp.sh up spot|ondemand  create it (~10 min first boot)
#   infra/gcp.sh tunnel            vLLM API on localhost:8001
#   infra/gcp.sh ssh [--command CMD] | stop | start | down
#   infra/gcp.sh push <local> <remote> | pull <remote> <local>
#   infra/gcp.sh serve             restart server, new settings
# No external IP (Columbia's org policy forbids them): SSH via
# IAP, internet via Cloud NAT. Powers off after 60 idle min.
# An L4 unless told otherwise (A100 40 GB: MACHINE=a2-highgpu-1g
# ACCEL=nvidia-tesla-a100; A100 80 GB: MACHINE=a2-ultragpu-1g
# ACCEL="", since a2-ultragpu includes the GPU in the machine type).
# SERVE_ENV is a file of KEY=value lines for serve.sh (MODEL, VLLM,
# VLLM_API_KEY, GPU_LOG, or SERVER_MODE=none for a training-only VM);
# `vllm serve` argument per line. MAX_RUN (e.g. 24h) stops the
# VM that long after each start, whatever it is doing.
set -euo pipefail
SERVE_ENV=${SERVE_ENV:+$(realpath "$SERVE_ENV")}
SERVE_ARGS=${SERVE_ARGS:+$(realpath "$SERVE_ARGS")}
cd "$(dirname "$0")"
VM=${VM:-aog-l4}
MACHINE=${MACHINE:-g2-standard-4}
ACCEL=${ACCEL-nvidia-l4}  # no colon: ACCEL="" means none
MAX_RUN=${MAX_RUN:-}
ZONES=${ZONES:-us-central1-a us-central1-b us-central1-c
       us-east1-b us-east1-c us-east1-d}
# the files the VM's startup script reads from its metadata
FILES=startup-script=vm-startup.sh,serve-sh=serve.sh
[ -f hf_serve.py ] && FILES+=,hf-serve=hf_serve.py
FILES+=${SERVE_ENV:+,serve-env=$SERVE_ENV}
FILES+=${SERVE_ARGS:+,serve-args=$SERVE_ARGS}

zone() {
  gcloud compute instances list --filter="name=$VM" \
    --format="value(zone.basename())"
}

nat() {
  gcloud compute routers describe aog-$1 --region=$1 \
    >/dev/null 2>&1 && return
  gcloud compute routers create aog-$1 --region=$1 \
    --network=default
  gcloud compute routers nats create aog-$1 --region=$1 \
    --router=aog-$1 --auto-allocate-nat-external-ips \
    --nat-all-subnet-ip-ranges
}

up() {
  local sched
  case $1 in
    spot) sched="--provisioning-model=SPOT
                 --instance-termination-action=STOP" ;;
    ondemand) sched=--provisioning-model=STANDARD ;;
    *) echo "usage: up spot|ondemand"; exit 1 ;;
  esac
  gcloud services enable compute.googleapis.com
  local fw="--allow=tcp:22,tcp:8001
            --source-ranges=35.235.240.0/20"
  # update, not skip: an old rule may still open :8000
  # shellcheck disable=SC2086
  if gcloud compute firewall-rules describe aog-iap \
      >/dev/null 2>&1; then
    gcloud compute firewall-rules update aog-iap $fw
  else
    gcloud compute firewall-rules create aog-iap \
      --network=default $fw
  fi
  for z in $ZONES; do
    nat "${z%-*}"
    # shellcheck disable=SC2086
    gcloud compute instances create $VM --zone="$z" \
      --machine-type="$MACHINE" --no-address \
      ${ACCEL:+--accelerator=type=$ACCEL,count=1} $sched \
      ${MAX_RUN:+--max-run-duration=$MAX_RUN} \
      --maintenance-policy=TERMINATE \
      --image-project=deeplearning-platform-release \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 \
      --boot-disk-size=100GB \
      --metadata=install-nvidia-driver=True \
      --metadata-from-file="$FILES" \
      && return
  done
  echo "no $ACCEL capacity in: $ZONES"; exit 1
}

down() {
  local z; z=$(zone)
  [ -z "$z" ] || gcloud compute instances delete $VM \
    --zone="$z" --quiet
  gcloud compute routers list --filter="name~^aog-" \
    --format="value(name,region.basename())" |
    while read -r name region; do
      gcloud compute routers delete "$name" \
        --region="$region" --quiet
    done
}

case ${1:-} in
  up) up "${2:-}" ;;
  ssh) shift; gcloud compute ssh $VM --zone="$(zone)" \
         --tunnel-through-iap "$@" ;;
  push) gcloud compute scp --recurse --tunnel-through-iap \
          --zone="$(zone)" "$2" "$VM:$3" ;;
  pull) gcloud compute scp --recurse --tunnel-through-iap \
          --zone="$(zone)" "$VM:$2" "$3" ;;
  tunnel) gcloud compute start-iap-tunnel $VM 8001 \
            --local-host-port=localhost:8001 --zone="$(zone)" ;;
  serve)
    gcloud compute instances add-metadata $VM \
      --zone="$(zone)" --metadata-from-file="$FILES"
    gcloud compute ssh $VM --zone="$(zone)" \
      --tunnel-through-iap \
      --command "sudo google_metadata_script_runner startup" ;;
  stop|start) gcloud compute instances "$1" $VM \
                --zone="$(zone)" ;;
  down) down ;;
  *) sed -n 2,14p gcp.sh; exit 1 ;;
esac
