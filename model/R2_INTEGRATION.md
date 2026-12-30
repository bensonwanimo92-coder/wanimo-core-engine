# Wanimo R2 checkpoint bridge and loader

The Cloudflare Worker binds the existing R2 bucket `wanimo-models` as `MODEL_BUCKET`.
It reads the uploaded object `Wanimo_R2_Model_Package.zip` through authenticated routes:

- `GET /v1/training/package` — confirms object presence, size and ETag.
- `GET /v1/training/package/download` — streams the ZIP to the private GPU host.

Both routes require the same private `WANIMO_API_KEY` bearer secret as the inference API.
The Android app must never receive this key or the R2 credentials.

## Stage and inspect the package on the GPU host

Set these environment variables on the private inference host:

```bash
export WANIMO_API_BASE="https://YOUR-WORKER.workers.dev"
export WANIMO_API_KEY="YOUR_PRIVATE_WORKER_KEY"
python model/load_r2_package.py --output-dir /data/wanimo
```

The loader downloads the ZIP from R2 via the authenticated Worker, rejects unsafe ZIP paths,
symlinks and encrypted entries, enforces a 3 GiB expanded-size limit, extracts the package,
and writes `/data/wanimo/package_report.json`.

It does **not** blindly treat every training checkpoint as a ready-to-serve model:
- `transformers_model_candidate`: config, tokenizer and recognized weights are present; runtime compatibility still needs testing.
- `lora_adapter`: adapter needs its matching base model and a PEFT-compatible runtime.
- `training_checkpoint_or_raw_weights`: conversion/resume metadata or the original training code is needed.
- `data_or_incomplete_checkpoint`: no recognized model weights were found.

The current Cloudflare Worker still serves its configured Workers AI catalogue model for chat.
R2 is storage only. Custom Wanimo checkpoint inference requires the staged package to pass inspection
and then be loaded by a compatible GPU-hosted inference server. A successful package download is
not a successful model inference test.
