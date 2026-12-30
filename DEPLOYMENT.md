# Deploy Wanimo Core Worker

## Cloudflare dashboard Git deployment settings

Use repository `bensonwanimo92-coder/wanimo-core-engine`, production branch `main`,
root directory `/`, framework preset `None` / `Other`, and deploy command
`npx wrangler deploy`. Run `npm install` if a separate install command is requested.

## Required Cloudflare bindings and secrets

The repository's `wrangler.toml` declares:
- Workers AI binding: `AI`
- R2 binding: `MODEL_BUCKET` -> bucket `wanimo-models`
- R2 object key: `Wanimo_R2_Model_Package.zip`

Set the Worker secret `WANIMO_API_KEY` to a strong private-test key. Do not commit it,
send it in chat, or place it in the Android APK. Ensure the selected Cloudflare account owns
the `wanimo-models` bucket before deploying.

## Deploy

```bash
npm install
npx wrangler secret put WANIMO_API_KEY
npx wrangler deploy
```

## Verify the R2 bridge

```bash
curl -i https://YOUR-WORKER.workers.dev/v1/training/package \
  -H "Authorization: Bearer YOUR_PRIVATE_WORKER_KEY"
```

Expected JSON includes `"status":"available"` and the uploaded object's byte size.
Then stage and inspect it on the private GPU host:

```bash
export WANIMO_API_BASE="https://YOUR-WORKER.workers.dev"
export WANIMO_API_KEY="YOUR_PRIVATE_WORKER_KEY"
python model/load_r2_package.py --output-dir /data/wanimo
```

The loader reports whether the ZIP contains a full Transformers model, a LoRA adapter,
raw training checkpoints, or no recognized weights. It does not guess the training format.

## Important runtime boundary

The Worker can securely stream the R2 object but cannot load multi-gigabyte custom weights.
The existing chat route continues to use Workers AI until a compatible GPU host loads and
passes inference tests with the custom checkpoint. Do not claim the custom model is live until
that test and the Android-to-API test both pass.
