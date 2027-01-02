import test from "node:test";
import assert from "node:assert/strict";
import { Monitor, measure } from "../frontend/monitor.mjs";

// Exercise the actual page's camera loop without a real camera or worker.
test("live tracking distinguishes delayed responses from missing faces", async (t) => {
  const elements = new Map(), listeners = {};
  const gradient = { addColorStop() {} };
  const ctx = new Proxy({}, {
    get: (_, name) => name === "createLinearGradient" ? () => gradient : () => {},
    set: () => true,
  });
  const element = () => ({
    textContent: "", dataset: {}, style: {}, children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    querySelectorAll: () => [], setAttribute() {},
    getContext: () => ctx, clientWidth: 640, clientHeight: 480,
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    showModal() {}, play: async () => {},
    readyState: 2, currentTime: 0, videoWidth: 640, videoHeight: 480,
  });
  const $ = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  const workers = [], tracks = [], intervals = new Set();
  let now = 0;
  function stub(name, value) {
    const original = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { configurable: true, value });
    t.after(() => original
      ? Object.defineProperty(globalThis, name, original)
      : delete globalThis[name]);
  }
  stub("document", {
    querySelector: $, querySelectorAll: () => [], createElement: element,
    addEventListener: (name, handler) => { listeners[name] = handler; },
    hidden: false,
  });
  stub("window", { addEventListener() {} });
  stub("location", { hash: "" });
  stub("localStorage", { getItem: () => null, setItem() {} });
  stub("devicePixelRatio", 1);
  stub("performance", { now: () => now });
  stub("navigator", { mediaDevices: {
    async getUserMedia() {
      const track = { stopped: false, stop() { this.stopped = true; } };
      tracks.push(track);
      return { getTracks: () => [track], getVideoTracks: () => [track] };
    },
  } });
  stub("createImageBitmap", async () => ({ close() {} }));
  stub("setInterval", (fn) => { intervals.add(fn); return fn; });
  stub("clearInterval", (fn) => intervals.delete(fn));
  stub("setTimeout", () => 0);
  stub("clearTimeout", () => {});
  stub("Worker", class {
    constructor() { this.frames = []; workers.push(this); }
    postMessage(data) { if (data.frame) this.frames.push(data); }
    terminate() { this.terminated = true; }
    async reply(data) { await this.onmessage({ data }); }
  });
  const samples = [];
  const original = Monitor.prototype.update;
  t.mock.method(Monitor.prototype, "update", function (time, sample) {
    samples.push({ time, sample });
    return original.call(this, time, sample);
  });
  const face = Array.from({ length: 478 }, () => ({ x: .5, y: .5 }));
  for (const [i, x, y] of [
    [33,.3,.4], [133,.4,.4], [362,.6,.4], [263,.7,.4],
    [160,.33,.38], [144,.33,.42], [158,.37,.38], [153,.37,.42],
    [385,.63,.38], [380,.63,.42], [387,.67,.38], [373,.67,.42],
    [78,.4,.65], [308,.6,.65], [13,.5,.64], [14,.5,.66], [1,.5,.5],
  ]) face[i] = { x, y };
  assert.ok(measure([face], 640, 480));
  await import("../frontend/app.mjs");
  const start = async () => {
    $("#start").onclick();
    const worker = workers.at(-1);
    await worker.reply({ ready: true });
    return worker;
  };
  const tick = async (time) => {
    now = time;
    $("video").currentTime = time / 1000;
    for (const fn of intervals) await fn();
  };
  const reply = (worker, frame, faces = [face]) => worker.reply({ time: frame.time, faces });

  const worker = await start();
  await tick(80);
  now = 160;
  await reply(worker, worker.frames[0]);
  assert.ok(samples.at(-1).sample);
  assert.equal($("#status").textContent, "Calibrating");

  // A slow reply is superseded by the watchdog's null sample.
  await tick(160);
  for (let time = 240; time <= 640; time += 80) await tick(time);
  assert.equal(samples.at(-1).sample, null);
  assert.equal($("#status").textContent, "Tracking delayed");
  assert.match($("#tip").children[0].textContent, /fresh.*tracking/i);
  const validCount = samples.filter((s) => s.sample).length;
  now = 720;
  await reply(worker, worker.frames[1]);
  assert.equal(samples.filter((s) => s.sample).length, validCount);
  assert.equal($("#status").textContent, "Tracking delayed");

  // A fresh missing-face result should use the existing positioning advice.
  await tick(720);
  now = 800;
  await reply(worker, worker.frames[2], []);
  assert.equal($("#status").textContent, "Tracking lost");
  assert.equal($("#tip").children[0].textContent, "Center one face in the frame");
  await tick(800);
  now = 880;
  await reply(worker, worker.frames[3]);
  assert.equal($("#status").textContent, "Calibrating");
  assert.equal(samples.filter((s) => s.sample).length, validCount + 1);

  // Hidden-page cleanup also prevents an old worker from affecting a new run.
  await tick(880);
  document.hidden = true;
  listeners.visibilitychange();
  assert.equal(worker.terminated, true);
  assert.equal(tracks[0].stopped, true);
  assert.equal(intervals.size, 0);
  document.hidden = false;
  const next = await start();
  const before = samples.length;
  await reply(worker, worker.frames[4]);
  assert.equal(samples.length, before);
  await tick(960);
  now = 1040;
  await reply(next, next.frames[0]);
  assert.ok(samples.at(-1).sample);
  assert.equal($("#status").textContent, "Calibrating");

  // Even if the timer itself was delayed, a result older than 450ms
  // must not be accepted as a current measurement.
  await tick(1120);
  const beforeLate = samples.filter((s) => s.sample).length;
  now = 1571;
  await reply(next, next.frames[1]);
  assert.equal(samples.filter((s) => s.sample).length, beforeLate);
  assert.equal(samples.at(-1).sample, null);
  assert.equal($("#status").textContent, "Tracking delayed");

  await tick(1600);
  now = 1680;
  await reply(next, next.frames[2]);
  assert.ok(samples.at(-1).sample);
  assert.equal($("#status").textContent, "Calibrating");
});
