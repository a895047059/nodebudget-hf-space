# Deploying to Hugging Face Spaces

This repository is ready to publish directly to Hugging Face Spaces (Gradio SDK 5.29.0, free CPU Basic hardware tier, zero secrets required).

## Prerequisites

1. Install the Hugging Face CLI:
   ```bash
   pip install -U huggingface_hub
   ```
2. Authenticate once with a **write-scoped** HF token:
   ```bash
   huggingface-cli login
   ```

## Option 1 — One-Command Upload (`huggingface-cli`)

Replace `<YOUR_HF_USER>` with your Hugging Face username (creates the Space if it does not yet exist, then uploads only production Space files):

```bash
huggingface-cli repo create nodebudget-vram-checker --type space --space_sdk gradio --yes || true
huggingface-cli upload <YOUR_HF_USER>/nodebudget-vram-checker . . \
  --repo-type space \
  --exclude ".git/*" --exclude ".claude/*" --exclude "tests/*" --exclude "__pycache__/*" --exclude ".pytest_cache/*"
```

## Option 2 — Standard Git Push

```bash
git remote add hf https://huggingface.co/spaces/<YOUR_HF_USER>/nodebudget-vram-checker
git push hf main
```

## Post-Deploy Verification Checklist

1. Open `https://huggingface.co/spaces/<YOUR_HF_USER>/nodebudget-vram-checker` and confirm the Space transitions to **Running**.
2. Test a live public repo lookup (`Qwen/Qwen2.5-Coder-32B-Instruct`, `Q4_K_M`, `Q8_0`, `32k`) and confirm the summary reports `Live config.json fetched directly from Hugging Face`.
3. Test a gated repo lookup (`meta-llama/Llama-3.3-70B-Instruct`) and confirm clean fallback to published architecture specs without errors.
4. Confirm the MCP schema endpoint responds at:
   `https://<YOUR_HF_USER>-nodebudget-vram-checker.hf.space/gradio_api/mcp/schema`
5. Click the pre-filled **Open 24-Month TCO & Docker Blueprints on NodeBudget** link and confirm `https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/` opens with the matching model class selected.
