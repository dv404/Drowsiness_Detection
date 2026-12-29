"""Install only the browser assets needed for local MediaPipe inference."""
import hashlib
import io
import tarfile
from pathlib import Path

import httpx

VENDOR = Path(__file__).resolve().parents[1] / "frontend/vendor"
PACKAGE = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.32.tgz"
MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
FILES = {
    "vision.mjs": "de83c48ff329717a27aeb528d5ef5f47f077c628a5302dc483aca5b513e7464b",
    "wasm/vision_wasm_internal.js": "6f6b86509cf9e163ea1cfec7edc8cf53732699c04781e4c21c557c1ba402310e",
    "wasm/vision_wasm_internal.wasm": "cb3ec20026a9aecc2a81a93c25630ceb5389297ddb7a5f0bd61dd09cde606b9b",
    "wasm/vision_wasm_nosimd_internal.js": "9f8fc960e363f0fb2f42f7937b97ae9cf9a5630490f71031fa90caa9bb121938",
    "wasm/vision_wasm_nosimd_internal.wasm": "924274fcd5ac8985f6570a8573e7971b7bd2d580ba1b8f3beb0ba8f95db6347c",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}


def download(url):
    response = httpx.get(url, timeout=45, follow_redirects=True)
    response.raise_for_status()
    return response.content


def prepare(root=VENDOR):
    def valid(name, data):
        return hashlib.sha256(data).hexdigest() == FILES[name]

    def save(name, data):
        if not valid(name, data):
            raise ValueError(f"Unexpected checksum for {name}")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(path)

    needed = {name for name in FILES
              if not (root / name).is_file() or not valid(name, (root / name).read_bytes())}
    if "face_landmarker.task" in needed:
        save("face_landmarker.task", download(MODEL))
        needed.remove("face_landmarker.task")
    if needed:
        with tarfile.open(fileobj=io.BytesIO(download(PACKAGE)), mode="r:gz") as archive:
            for name in sorted(needed):
                member = "vision_bundle.mjs" if name == "vision.mjs" else name
                with archive.extractfile("package/" + member) as data:
                    save(name, data.read())


if __name__ == "__main__":
    prepare()
    print("DDS is ready. Run python -m backend.server")
