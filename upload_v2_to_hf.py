"""One-command helper to upload trained v2 weights to a NEW Hugging Face repo (never touches v1)."""
import os
from huggingface_hub import HfApi, login

HF_USER = os.environ.get("HF_USER", "Elixir1")
REPO_ID = f"{HF_USER}/multilingual-dialogue-models-v2"
LOCAL_DIR = os.path.join(os.path.dirname(__file__), "..", "kaggle_v2_final", "dialogue_project_v2")

login()
api = HfApi()
api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

for fname in ["bpe_tokenizer_v2.json", "gru_v2_best.pt", "scratch_tf_v2_best.pt", "loss_curves_v2.png", "gru_attention.png"]:
    p = os.path.join(LOCAL_DIR, fname)
    if os.path.exists(p):
        print(f"Uploading {fname}...")
        api.upload_file(path_or_fileobj=p, path_in_repo=fname, repo_id=REPO_ID, repo_type="model")

adapter_dir = os.path.join(LOCAL_DIR, "mbart_lora_adapter")
if os.path.exists(adapter_dir):
    print("Uploading mbart_lora_adapter/...")
    api.upload_folder(folder_path=adapter_dir, path_in_repo="mbart_lora_adapter", repo_id=REPO_ID, repo_type="model")

print(f"Done! v2 model repo ready at: https://huggingface.co/{REPO_ID}")
