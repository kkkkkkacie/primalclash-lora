"""从 hf-mirror 下载 SD1.5 训练必需组件，跳过 safety_checker/feature_extractor。"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"  # xet 加速服务不通，走普通 HTTP

from huggingface_hub import snapshot_download

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LOCAL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "sd15")

print(f"downloading {MODEL_ID} -> {LOCAL_DIR}", flush=True)
path = snapshot_download(
    repo_id=MODEL_ID,
    local_dir=LOCAL_DIR,
    allow_patterns=[
        "model_index.json",
        "tokenizer/*",
        "text_encoder/*",
        "vae/*",
        "unet/*",
        "scheduler/*",
    ],
    ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*safety*"],
    max_workers=8,
)
print(f"DONE: {path}", flush=True)
