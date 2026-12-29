import { createHash } from "node:crypto";
import { copyFile, cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
process.chdir(root);
const dir = "frontend/vendor";
await mkdir(dir, { recursive: true });
const library = "node_modules/@mediapipe/tasks-vision";
await copyFile(library + "/vision_bundle.mjs", dir + "/vision.mjs");
await cp(library + "/wasm", dir + "/wasm", { recursive: true });
const model = dir + "/face_landmarker.task";
const sha = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff";
const valid = (data) => data && createHash("sha256").update(data).digest("hex") === sha;
if (!valid(await readFile(model).catch(() => null))) {
  const response = await fetch(
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    { signal: AbortSignal.timeout(45000) },
  );
  if (!response.ok) throw Error("Model download failed: " + response.status);
  const data = Buffer.from(await response.arrayBuffer());
  if (!valid(data)) throw Error("Unexpected model checksum");
  await writeFile(model, data);
}
console.log("DDS is ready. Run npm start.");
