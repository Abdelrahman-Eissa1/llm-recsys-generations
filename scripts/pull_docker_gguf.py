"""Download a GGUF model packaged as an OCI artifact on Docker Hub (namespace `ai/`).

Usage: python pull_docker_gguf.py ai/qwen2.5:3B-Q4_K_M  OUT_DIR
Only needed when Hugging Face / Ollama are unreachable; otherwise use Ollama
(`ollama pull qwen2.5:3b`) or Hugging Face GGUF files directly.
"""
import json, os, sys, urllib.request, hashlib

def get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=60)

def main(ref, out_dir):
    repo, tag = ref.split(":")
    tok = json.load(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
    h = {"Authorization": f"Bearer {tok}",
         "Accept": "application/vnd.oci.image.manifest.v1+json,application/vnd.oci.image.index.v1+json"}
    man = json.load(get(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", h))
    if "manifests" in man:  # index -> take first
        man = json.load(get(f"https://registry-1.docker.io/v2/{repo}/manifests/{man['manifests'][0]['digest']}", h))
    # older packages: mediaType *.gguf*; newer (CNCF model spec): generic weight layers, possibly
    # several (e.g. main weights + multimodal projector) -> the language model is the largest one
    ggufs = [l for l in man["layers"] if "gguf" in l["mediaType"] or "model.weight" in l["mediaType"]]
    if not ggufs:
        raise SystemExit(f"no weight layer: {[l['mediaType'] for l in man['layers']]}")
    layer = max(ggufs, key=lambda l: l["size"])
    print("layers:", [(l["mediaType"], l["size"], (l.get("annotations") or {})) for l in ggufs])
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, repo.split("/")[1] + "_" + tag + ".gguf")
    if os.path.exists(out) and os.path.getsize(out) == layer["size"]:
        print("exists", out); return out
    r = get(f"https://registry-1.docker.io/v2/{repo}/blobs/{layer['digest']}", {"Authorization": f"Bearer {tok}"})
    sha = hashlib.sha256()
    with open(out + ".part", "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk); sha.update(chunk)
    if "sha256:" + sha.hexdigest() != layer["digest"]:
        raise SystemExit("digest mismatch")
    with open(out + ".part", "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("downloaded layer is not a GGUF file")
    os.replace(out + ".part", out)
    print("ok", out, layer["size"])
    return out

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
