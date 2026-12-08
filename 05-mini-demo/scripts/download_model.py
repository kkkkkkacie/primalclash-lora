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
# 兼容新版 transformers/diffusers：hf-mirror 下载的权重名带 .fp16 后缀，
# 新版本只认标准名（model.safetensors / diffusion_pytorch_model.safetensors）。
# 建软链指向原文件，避免重复占用 2GB 空间。
LINKS = [
    ("text_encoder/model.fp16.safetensors", "text_encoder/model.safetensors"),
    ("unet/diffusion_pytorch_model.fp16.safetensors", "unet/diffusion_pytorch_model.safetensors"),
    ("vae/diffusion_pytorch_model.fp16.safetensors", "vae/diffusion_pytorch_model.safetensors"),
]
for src_name, link_name in LINKS:
    src = os.path.join(LOCAL_DIR, src_name)
    link = os.path.join(LOCAL_DIR, link_name)
    if os.path.exists(src) and not os.path.exists(link):
        os.symlink(os.path.basename(src_name), link)
        print(f"linked: {link_name} -> {os.path.basename(src_name)}", flush=True)

print(f"DONE: {path}", flush=True)
