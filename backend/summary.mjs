import { readFile } from "node:fs/promises";
import { parseEnv } from "node:util";

const DEFAULT_MODEL = "openai/gpt-oss-20b";
const endpoint = "https://api.groq.com/openai/v1/chat/completions";

// Read only these two settings. Saving backend/.env takes effect on the next request.
export async function settings(file = new URL(".env", import.meta.url), env = process.env) {
  let local = {};
  try {
    local = parseEnv(await readFile(file, "utf8"));
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  return {
    key: env.GROQ_API_KEY?.trim() || local.GROQ_API_KEY?.trim() || "",
    model: env.GROQ_MODEL?.trim() || local.GROQ_MODEL?.trim() || DEFAULT_MODEL,
  };
}

export function measurements(data) {
  if (!data || typeof data !== "object" || Array.isArray(data)) return null;
  const { seconds, coverage, closures, mouthOpenings, mlAlerts = null, peakScore = null, demo } = data;
  const allowed = { seconds, coverage, closures, mouthOpenings, mlAlerts, peakScore, demo };
  const count = value => Number.isInteger(value) && value >= 0 && value <= 1e7;
  if (Object.keys(data).some(k => !Object.hasOwn(allowed, k)) ||
      ![seconds, coverage, closures, mouthOpenings].every(count) || coverage > 100 ||
      typeof demo !== "boolean" || (mlAlerts !== null && !count(mlAlerts)) ||
      (peakScore !== null && (!count(peakScore) || peakScore > 100))) return null;
  return allowed;
}

const schema = {
  type: "object",
  additionalProperties: false,
  required: ["summary", "tracking"],
  properties: { summary: { type: "string" }, tracking: { type: "string" } },
};
const prompt = [
  "Write a brief DDS session report in plain English. Return JSON with exactly two strings.",
  "summary: one or two sentences about recorded events. Identify simulated sessions when demo is true.",
  "Distinguish model warnings (mlAlerts) from long eye closures (closures). They can overlap. Never add them.",
  "Mouth openings do not establish yawns. peakScore is an uncalibrated score out of 100, never a probability.",
  "tracking: one sentence explaining coverage (the percentage of session time tracked) and any gaps.",
  "Only use supplied measurements. Null means unavailable. Never infer a cause, health, sleep or driving safety.",
  "Do not give advice or include markdown.",
].join(" ");

export async function summarize(config, data, request = fetch) {
  const strict = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"].includes(config.model);
  try {
    const response = await request(endpoint, {
      method: "POST",
      redirect: "error",
      signal: AbortSignal.timeout(18000),
      headers: { Authorization: "Bearer " + config.key, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: config.model,
        max_completion_tokens: 1024,
        ...(strict ? { reasoning_effort: "low" } : {}),
        response_format: strict
          ? { type: "json_schema", json_schema: { name: "dds_report", strict: true, schema } }
          : { type: "json_object" },
        messages: [
          { role: "system", content: prompt },
          { role: "user", content: JSON.stringify(data) },
        ],
      }),
    });
    if ([401, 403].includes(response.status)) return [502, { error: "credentials" }];
    if (response.status === 429) return [429, { error: "limit" }];
    if (!response.ok) return [502, { error: "provider" }];
    const content = (await response.json()).choices[0].message.content;
    const result = JSON.parse(content);
    const valid = value => typeof value === "string" && value.trim() && value.length <= 600;
    if (Object.keys(result).length !== 2 || !valid(result.summary) || !valid(result.tracking))
      return [502, { error: "format" }];
    return [200, { summary: result.summary.trim(), tracking: result.tracking.trim() }];
  } catch (error) {
    return error.name === "TimeoutError"
      ? [504, { error: "timeout" }]
      : [502, { error: "provider" }];
  }
}
