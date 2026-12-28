import http from "node:http";
import { readFile } from "node:fs/promises";

const port = Number(process.env.PORT || 4173);
const dir = new URL("../web/", import.meta.url);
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
const apiKey = process.env.GROQ_API_KEY;
let nextCall = 0;
const server = http.createServer(async (req, res) => {
  const send = (status, obj) => {
    res.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store" });
    res.end(JSON.stringify(obj));
  };
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Permissions-Policy", "camera=(self), microphone=()");
  if (!["localhost:" + port, "127.0.0.1:" + port].includes(req.headers.host)) return send(403, {});
  try {
    if (req.method === "GET" && req.url === "/api/status") return send(200, { ai: !!apiKey });
    if (req.method === "POST" && req.url === "/api/summary") {
      if (!apiKey) return send(503, {});
      if (
        req.headers.origin !== "http://" + req.headers.host ||
        req.headers["content-type"] !== "application/json"
      )
        return send(403, {});
      if (Date.now() < nextCall) return send(429, {});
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
      const valid = (v) => Number.isInteger(v) && v >= 0 && v <= 1e7;
      if (
        !data ||
        ![data.seconds, data.coverage, data.closures, data.mouthOpenings].every(valid) ||
        data.coverage > 100 ||
        typeof data.demo !== "boolean"
      )
        return send(400, {});
      const { seconds, coverage, closures, mouthOpenings, demo } = data;
      nextCall = Date.now() + 5000;
      const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        signal: AbortSignal.timeout(12000),
        headers: { Authorization: "Bearer " + apiKey, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: process.env.GROQ_MODEL || "llama-3.1-8b-instant",
          temperature: 0,
          max_tokens: 150,
          response_format: { type: "json_object" },
          messages: [
            {
              role: "system",
              content:
                "Return JSON with one string field summary. Summarize only these measurements in two short sentences. Coverage is a percent. Closures are long eye closures. Identify simulated data if demo. No inference about sleep, health, or driving safety. No advice. Do not identify mouth openings as yawns.",
            },
            {
              role: "user",
              content: JSON.stringify({ seconds, coverage, closures, mouthOpenings, demo }),
            },
          ],
        }),
      });
      if (!response.ok) return send(502, {});
      const text = JSON.parse((await response.json()).choices[0].message.content).summary;
      if (typeof text !== "string" || !text.trim() || text.length > 600) return send(502, {});
      return send(200, { summary: text });
    }
    if (!["GET", "HEAD"].includes(req.method)) return send(405, {});
    const path = req.url.split("?")[0].slice(1) || "index.html";
    const type = mime[path.split(".").pop()];
    if (!type || !/^[a-zA-Z0-9_./-]+$/.test(path) || path.includes("..") || path.startsWith("/"))
      return send(404, {});
    const file = await readFile(new URL(path, dir));
    res.writeHead(200, { "Content-Type": type, "Cache-Control": "no-cache" });
    res.end(file);
  } catch (error) {
    send(error.code === "ENOENT" ? 404 : 502, {});
  }
});
server.listen(port, "127.0.0.1", () => console.log("DDS · http://127.0.0.1:" + port));
