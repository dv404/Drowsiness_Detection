import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createDDS } from "../backend/server.mjs";
import { settings, summarize } from "../backend/summary.mjs";

const sample = { seconds: 20, coverage: 95, closures: 1, mouthOpenings: 1, mlAlerts: 1, peakScore: 99, demo: true };
const generated = { summary: "This demo recorded one warning.", tracking: "Tracking covered 95% of the session." };
const reply = value => Response.json({ choices: [{ message: { content: JSON.stringify(value) } }] });

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), "dds-config-"));
  const file = join(dir, ".env");
  const calls = [];
  const server = createDDS({
    config: () => settings(file, {}),
    request: async (url, options) => {
      calls.push({ url, options });
      return reply(generated);
    },
  });
  t.after(async () => {
    server.close();
    await rm(dir, { recursive: true, force: true });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const url = "http://127.0.0.1:" + server.address().port;
  const post = (body, origin = url) => fetch(url + "/api/summary", {
    method: "POST", headers: { origin, "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  return { calls, post, file, url };
}

test("summary stays off until configured, then sends only measurements and accepts structured output", async t => {
  const { calls, post, file, url } = await fixture(t);
  const status = async () => (await fetch(url + "/api/status")).json();
  assert.deepEqual(await status(), { ai: false });
  assert.equal((await post(sample)).status, 503);
  assert.equal(calls.length, 0);
  await writeFile(file, 'GROQ_API_KEY="test-only"\n');
  assert.deepEqual(await status(), { ai: true });
  assert.equal((await settings(file, { GROQ_API_KEY: "override" })).key, "override");
  assert.deepEqual(await (await post(sample)).json(), generated);
  assert.equal((await post(sample)).status, 429);
  assert.equal(calls.length, 1);
  const {url: target, options} = calls[0];
  assert.equal(target, "https://api.groq.com/openai/v1/chat/completions");
  assert.equal(options.headers.Authorization, "Bearer test-only");
  const payload = JSON.parse(options.body);
  assert.equal(payload.response_format.json_schema.strict, true);
  assert.deepEqual(JSON.parse(payload.messages.at(-1).content), sample);
  assert.ok(!options.body.includes("test-only"));
});

test("invalid metrics, extra fields, and other origins never reach Groq", async t => {
  const { calls, post, file, url } = await fixture(t);
  await writeFile(file, "GROQ_API_KEY=test-only");
  for (const extra of [{ video: "private" }, { peakScore: 110 }, { coverage: -1 }, { mlAlerts: "1" }, { demo: 1 }])
    assert.equal((await post({ ...sample, ...extra })).status, 400);
  assert.equal((await post(sample, "https://example.org")).status, 403);
  assert.equal((await post({ extra: "x".repeat(520) })).status, 413);
  for (const path of ["/.env", "/backend/.env", "/backend/summary.mjs", "/data/processed/windows.json"])
    assert.equal((await fetch(url + path)).status, 404);
  assert.equal(calls.length, 0);
});

test("provider errors and malformed output are contained", async () => {
  const config = { key: "test-only", model: "openai/gpt-oss-20b" };
  for (const [status, error] of [[401, "credentials"], [429, "limit"], [500, "provider"]]) {
    const result = await summarize(config, sample, async () => new Response("private", { status }));
    assert.deepEqual(result[1], {error});
  }
  assert.equal((await summarize(config, sample, async () => reply({summary: "partial"})))[0], 502);
  assert.equal((await summarize(config, sample, async () => { throw new DOMException("", "TimeoutError"); }))[0], 504);
});
