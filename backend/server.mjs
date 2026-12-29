import http from "node:http";
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import { settings, measurements, summarize } from "./summary.mjs";

const dir = new URL("../frontend/", import.meta.url);
const mime = {
  html: "text/html",
  mjs: "text/javascript",
  js: "text/javascript",
  css: "text/css",
  wasm: "application/wasm",
  svg: "image/svg+xml",
  task: "application/octet-stream",
  mediapipe: "text/plain",
};
export function createDDS({ config = settings, request = fetch } = {}) {
  let nextCall = 0;
  const server = http.createServer(async (req, res) => {
    const { port } = server.address();
    const send = (status, obj) => {
      res.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify(obj));
    };
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader("Permissions-Policy", "camera=(self), microphone=()");
    if (!["localhost:" + port, "127.0.0.1:" + port].includes(req.headers.host)) return send(403, {});
    try {
      if (req.method === "GET" && req.url === "/api/status") return send(200, { ai: !!(await config()).key });
      if (req.method === "POST" && req.url === "/api/summary") {
        if (
          req.headers.origin !== "http://" + req.headers.host ||
          req.headers["content-type"] !== "application/json"
        )
          return send(403, {});
        let raw = "";
        for await (const chunk of req) {
          raw += chunk;
          if (raw.length > 512) return send(413, {});
        }
        let data;
        try {
          data = JSON.parse(raw);
        } catch {
          return send(400, {});
        }
        const inputs = measurements(data);
        if (!inputs) return send(400, { error: "input" });
        const api = await config();
        if (!api.key) return send(503, { error: "setup" });
        if (Date.now() < nextCall) return send(429, { error: "limit" });
        nextCall = Date.now() + 5000;
        const [status, result] = await summarize(api, inputs, request);
        return send(status, result);
      }
      if (!["GET", "HEAD"].includes(req.method)) return send(405, {});
      const path = req.url.split("?")[0].slice(1) || "index.html";
      const extension = path.split(".").pop();
      if (!Object.hasOwn(mime, extension) || !/^[a-zA-Z0-9_./-]+$/.test(path) ||
          path.split("/").some(part => !part || part.startsWith("."))) return send(404, {});
      const type = mime[extension];
      const file = await readFile(new URL(path, dir));
      res.writeHead(200, { "Content-Type": type, "Cache-Control": "no-cache" });
      res.end(file);
    } catch (error) {
      send(error.code === "ENOENT" ? 404 : 502, {});
    }
  });
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT || 4173);
  createDDS().listen(port, "127.0.0.1", () => console.log("DDS · http://127.0.0.1:" + port));
}
