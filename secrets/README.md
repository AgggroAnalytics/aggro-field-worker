# GEE credentials (SOPS, no k8s secrets)

Credentials are **not** stored in Kubernetes. The worker loads them via SOPS at startup.

## One-time setup

1. **Age key** (if you don’t have one for this repo):
   ```bash
   age-keygen -o secrets/sops/age.key
   ```
   Add the **public** key to the repo root `.sops.yaml` in the `aggro-field-worker/secrets/` rule.

2. **Encrypt your GEE service account JSON** — use `--output` so SOPS picks the right rule (path must match `.sops.yaml`). From **aggrov5** repo root:
   ```bash
   sops -e --output aggro-field-worker/secrets/gee/credentials.json.enc /path/to/your-gee-service-account.json
   ```
   From **aggro-field-worker** dir:
   ```bash
   sops -e --output secrets/gee/credentials.json.enc /path/to/your-gee-service-account.json
   ```
   Commit `credentials.json.enc`; the private key stays in `secrets/sops/age.key` (gitignored).

3. **Run the worker** with the encrypted path (and optional key path):
   ```bash
   cd aggro-field-worker
   GEE_CREDENTIALS_ENC=secrets/gee/credentials.json.enc uv run python run_worker.py
   ```
   If the age key is at `secrets/sops/age.key` (relative to cwd), you don’t need to set `SOPS_AGE_KEY_FILE`. Otherwise:
   ```bash
   GEE_CREDENTIALS_ENC=secrets/gee/credentials.json.enc SOPS_AGE_KEY_FILE=/path/to/age.key uv run python run_worker.py
   ```

The worker decrypts the file to a temp path and sets `GOOGLE_APPLICATION_CREDENTIALS` before starting. Requires `sops` on PATH.

**From repo root:**
```bash
GEE_CREDENTIALS_ENC=aggro-field-worker/secrets/gee/credentials.json.enc uv run --project aggro-field-worker python run_worker.py
```
(Key is resolved from `aggro-field-worker/secrets/sops/age.key` when cwd is repo root.)
