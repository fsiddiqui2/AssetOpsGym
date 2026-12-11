# The final study's runs (2026-12-11)

Qwen/Qwen3-8B on vLLM 0.32.0 (PyPI build), one spot A100
40 GB on GCP, the gym and the agent on a laptop. Three
server configurations, each its own flag file here:

| file | change | streams | reps |
|---|---|---|---|
| `default.args` | none | 1 4 8 12 16 | 3 |
| `fp8.args` | `--kv-cache-dtype fp8` | 8 12 16 | 3 |
| `nocache.args` | `--no-enable-prefix-caching` | 1 4 | 3 |

`serve.env` holds the rest of the server's settings. Results:
W&B project `hpml-projects/assetopsgym`, runs tagged
`default`, `fp8`, `nocache`.

## Server

```sh
cp infra/study/serve.env /tmp/serve.env
echo "VLLM_API_KEY=$KEY" >> /tmp/serve.env  # any secret
export VM=aog-a100 MACHINE=a2-highgpu-1g \
  ACCEL=nvidia-tesla-a100 MAX_RUN=20h SERVE_ENV=/tmp/serve.env
SERVE_ARGS=infra/study/default.args infra/gcp.sh up spot
infra/gcp.sh tunnel   # leave running; vLLM on localhost:8001
```

Between configurations, restart vLLM with the next file and
wait for `curl localhost:8001/health`:

```sh
SERVE_ARGS=infra/study/fp8.args infra/gcp.sh serve
```

A preempted VM: `infra/gcp.sh start`; if its zone has no
capacity, `down` and `up` again (a new zone needs the tunnel
reopened). `infra/gcp.sh down` when done.

## Batches

With CouchDB up and `MAX_CONCURRENT_ENVS=16 uv run server`:

```sh
export OPENAI_API_KEY=$KEY GPU="A100 40 GB" SERVER="vLLM 0.32.0"
infra/sweep.sh curve
CONFIG=fp8 SERVING="--kv-cache-dtype fp8" LEVELS="8 12 16" \
  infra/sweep.sh curve
CONFIG=nocache LEVELS="1 4" \
  SERVING="prefix caching off (--no-enable-prefix-caching)" \
  infra/sweep.sh curve
```

`SERVING` is a label for W&B; a single word starting with
`--` is taken for an option and refused. For GPU
utilisation in each batch, point `GPU_LOG_FETCH` at a script
that prints the VM's `/var/log/gpu.csv`:

```sh
gcloud compute ssh aog-a100 --zone <zone> \
  --tunnel-through-iap --command "cat /var/log/gpu.csv"
```

Finished batches are skipped, so rerunning after a failure
costs the batch in flight only.
