import { Monitor, measure, HIGH } from "./monitor.mjs";
import { icons, draw, chart } from "./draw.mjs";

const $ = (s) => document.querySelector(s);
const video = $("video"),
  mesh = $("#mesh"),
  modal = $("dialog"),
  body = $("#body");
const specs = [
  ["eye", "Eye openness", "eye", "#2859ee"],
  ["mouth", "Mouth opening", "mouth", "#8450e6"],
  ["share", "Eyes closed", "timer", "#009e93"],
];
const LIVE_TIMEOUT = 450;
const format = (n) => String(n).padStart(2, "0");
function clock(ms) {
  const sec = Math.floor(ms / 1000);
  return format(Math.floor(sec / 60)) + ":" + format(sec % 60);
}
function element(tag, text, cls = "") {
  const item = document.createElement(tag);
  item.className = cls;
  item.textContent = text;
  return item;
}
const store = "dds.sessions.v1";
let sessions = [];
try {
  sessions = JSON.parse(localStorage.getItem(store) || "[]")
    .filter((s) => s && Number.isFinite(s.durationMs) && Array.isArray(s.events))
    .slice(0, 20);
} catch {}
function save() {
  try {
    localStorage.setItem(store, JSON.stringify(sessions));
  } catch {
    $("#past p").textContent = "Storage unavailable. History will last only until this page closes.";
  }
}
let current = null,
  last = null,
  audio,
  sound = true;
$("#signals").innerHTML = specs
  .map(
    ([key, label, icon]) =>
      '<div class="signal" id="' +
      key +
      '"><div><span class="label"><i data-i="' +
      icon +
      '"></i>' +
      label +
      "</span><b>—</b><small>" +
      (key === "mouth" ? "" : "%") +
      '</small></div><canvas aria-hidden="true"></canvas></div>',
  )
  .join("");
icons();
function enableAudio() {
  audio ??= new AudioContext();
  audio.resume().catch(() => {});
}
function tone() {
  if (!audio || !sound) return;
  for (const delay of [0, 0.25]) {
    const osc = audio.createOscillator(),
      gain = audio.createGain(),
      t = audio.currentTime + delay;
    osc.frequency.value = 740;
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.12, t + 0.025);
    gain.gain.linearRampToValueAtTime(0, t + 0.19);
    osc.connect(gain).connect(audio.destination);
    osc.start(t);
    osc.stop(t + 0.2);
  }
}
$("#sound").onclick = () => {
  sound = !sound;
  if (sound && current) {
    try { enableAudio(); } catch {}
  }
  $("#sound").setAttribute("aria-pressed", String(sound));
  $("#sound span").textContent = sound ? "Sound on" : "Sound off";
  $("#sound i").dataset.i = sound ? "volume" : "muted";
  icons($("#sound"));
};
function show(title) {
  $("#heading").textContent = title;
  body.replaceChildren();
  if (!modal.open) modal.showModal();
}
$(".close").onclick = () => modal.close();
$("#help").onclick = () => {
  show("How DDS works");
  body.innerHTML =
    "<p>Use DDS while seated at a desk. Center one face, look straight ahead and keep your eyes open naturally for three seconds.</p>" +
    "<p>DDS uses a GRU to catch rapid eyelid drooping and a tree model to review up to 36 seconds of eye, mouth and head movement. Higher scores mean a closer match to drowsy examples in its four-person training set. This score is not a probability. A warning needs a score of at least 55 for 0.6 seconds alongside signs of narrowing eyes or a head dip. A wide mouth alone can raise the score.</p>" +
    "<ul><li><b>Eye openness</b> compares eyelid separation with your calibration.</li>" +
    "<li><b>Mouth opening</b> is lip separation divided by mouth width. A ratio over 0.52 for 1.8 seconds is logged separately.</li>" +
    "<li><b>Eyes closed</b> shows the share of tracked time with both eyes below 48% of baseline over the last minute. It needs at least three seconds of data and 80% coverage.</li></ul>" +
    "<p>A continuous 1.2-second closure triggers one warning. An interruption resets the timer. Recalibrate when the person or camera changes.</p>" +
    "<p>The demo simulates readings. Live estimates can be wrong with glare, glasses or poor lighting. Never rely on DDS to decide whether to drive.</p>";
};
function report(r) {
  show((r.demo ? "Demo" : "Session") + " report");
  const coverage = Math.round((100 * r.trackedMs) / Math.max(1, r.durationMs));
  body.append(element("p", new Date(r.date).toLocaleString() + (r.demo ? " · Simulated readings" : "")));
  for (const [name, value] of [
    ["Duration", clock(r.durationMs)],
    ["Tracking coverage", coverage + "%"],
    ["Calibration", r.calibrated ? "Complete" : "Incomplete"],
    ...(r.model ? [
      [r.model === "dds-gru-v1" ? "Peak GRU score" : "Peak model score", r.peakScore == null ? "Insufficient data" : Math.floor(100 * r.peakScore) + " / 100"],
      ["Model warnings", r.mlAlerts],
    ] : []),
    ["Long eye closures", r.closures],
    ["Sustained mouth openings", r.mouthOpenings],
  ]) {
    const row = element("div", name, "row");
    row.append(element("b", value));
    body.append(row);
  }
  const summary = element(
    "p",
    r.calibrated
      ? "Counts describe visible events only. They cannot establish alertness."
      : "No usable baseline. Try again with better lighting.",
  );
  summary.id = "summary";
  const actions = element("div", "", "actions");
  const download = element("button", "Export JSON", "outline");
  download.onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }));
    a.download = "dds-" + r.date.replace(/[:.]/g, "-") + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  actions.append(download);
  if (r.calibrated) {
    const ask = element("button", "AI summary", "primary");
    summary.setAttribute("role", "status");
    ask.onclick = async () => {
      ask.disabled = true;
      ask.textContent = "Checking…";
      const setup = "Add GROQ_API_KEY to backend/.env, save it, then select AI summary again.";
      try {
        const status = await fetch("./api/status", { cache: "no-store" });
        if (!status.ok) throw Error();
        if (!(await status.json()).ai) {
          summary.textContent = setup;
          return;
        }
        if (!ask.isConnected || !modal.open || !confirm(
          "Send duration, tracking coverage, event counts, peak model score and demo status to Groq? Video, landmarks and timestamps stay on this device.",
        )) return;
        ask.textContent = "Writing…";
        summary.textContent = "Generating a session summary with Groq…";
        const response = await fetch("./api/summary", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            seconds: Math.round(r.durationMs / 1000),
            coverage,
            closures: r.closures,
            mouthOpenings: r.mouthOpenings,
            mlAlerts: r.mlAlerts ?? null,
            peakScore: r.peakScore == null ? null : Math.floor(100 * r.peakScore),
            demo: r.demo,
          }),
        });
        const result = await response.json();
        if (!response.ok) {
          const messages = {
            setup,
            credentials: "Groq rejected the credentials. Check the key and model access in backend/.env.",
            limit: "Request limit reached. Wait a moment and try again.",
            timeout: "Groq took too long to reply. Try again.",
          };
          summary.textContent = messages[result.error] || "Groq could not generate a summary. Your local report is still available.";
          return;
        }
        summary.replaceChildren(
          element("strong", r.demo ? "Groq summary · Simulated session" : "Groq summary"),
          element("span", result.summary),
          element("span", result.tracking),
          element("small", "AI-generated text can be inaccurate. Check the measurements above."),
        );
      } catch {
        summary.textContent = "AI summary unavailable. Your local report is still available.";
      } finally {
        ask.disabled = false;
        ask.textContent = "AI summary";
      }
    };
    actions.append(ask);
  }
  body.append(summary, actions);
  if (r.events.length) body.append(element("h3", "Event history"));
  for (const e of r.events.slice().reverse())
    body.append(element("div", clock(e.timeMs) + " · " + e.type, "row"));
}
function history(open) {
  if (current) return;
  $("#screen").hidden = open;
  $("#past").hidden = !open;
  $("#live").classList.toggle("selected", !open);
  $("#history").classList.toggle("selected", open);
  if (!open) {
    redraw();
    return;
  }
  const records = $("#records");
  records.replaceChildren();
  $("#clear").disabled = !sessions.length;
  if (!sessions.length)
    records.append(element("div", "Your completed sessions will appear here.", "empty"));
  for (const item of sessions) {
    const row = element("div", "", "row"),
      btn = element("button", "View report", "link");
    btn.onclick = () => report(item);
    row.append(
      element("b", item.demo ? "Demo" : "Camera"),
      element("span", new Date(item.date).toLocaleString()),
      element("small", clock(item.durationMs)),
      btn,
    );
    records.append(row);
  }
}
$("#history").onclick = () => history(true);
$("#live").onclick = () => history(false);
$("#clear").onclick = () => {
  if (confirm("Delete all stored DDS sessions from this browser?")) {
    sessions = [];
    save();
    last = null;
    $("#report").disabled = true;
    render(null);
    history(true);
  }
};
$("#report").onclick = () => {
  if (last) report(last);
};

function controls(busy, ready = false) {
  $("#history").disabled = busy;
  $("#start").hidden = $("#demo").hidden = busy;
  $("#end").hidden = !busy;
  $("#reset").hidden = !ready || current?.demo;
  $("#report").disabled = busy || !last;
}
function redraw() {
  draw(mesh, current?.live, current?.signal, current?.faces, video, current?.turn);
  for (const [key, , , color] of specs)
    chart($("#" + key + " canvas"), current?.series[key] || [], color);
}
function render(run, message) {
  const m = run?.monitor;
  const state = m?.state || "Standby";
  $("#clock").textContent = clock(m?.time || 0);
  const delayed = state === "Tracking lost" && run?.trackingDelayed;
  $("#status").textContent = (run?.demo ? "Demo · " : "") + (delayed ? "Tracking delayed" : state);
  $("#status").dataset.mode = !run ? "" : m.alarmed || m.high ? "alert" : state === "Monitoring" ? "ok" : "wait";
  let tip = message || "Start your camera or try the demo";
  if (run) {
    tip = m.alarmed
      ? "Prolonged eye closure detected"
      : m.high ? "Possible drowsiness · Take a break"
      : state === "Tracking lost"
        ? delayed ? "Waiting for fresh camera tracking · Try closing other apps" : "Center one face in the frame"
        : !m.baseline
          ? "Look ahead with eyes open · " + Math.floor(100 * (m.progress || 0)) + "%"
          : m.opened
            ? "Sustained mouth opening"
            : run.demo
              ? "Simulated readings · 20 seconds"
              : "";
  }
  $("#tip").replaceChildren(...(tip ? [element("span", tip)] : []));
  const score = m?.score;
  const number = score == null ? null : Math.floor(score * 100);
  $("#score").textContent = number ?? "—";
  $("#fill").style.width = (number ?? 0) + "%";
  $("#prediction").dataset.level = score >= HIGH ? "high" : score >= .5 ? "watch" : "";
  let level = "Waiting for session";
  if (run) {
    if (state === "Tracking lost") level = "Tracking paused";
    else if (!m.baseline) level = "Calibrating";
    else if (score == null) level = "Gathering " + m.window.rows.length + " / 16";
    else if (m.high) level = "Possible drowsiness";
    else level = score >= HIGH ? "High score" : score >= .5 ? "Moderate" : "Low";
  }
  $("#level").textContent = level;
  $("#closings").textContent = m?.closures || 0;
  $("#openings").textContent = m?.openings || 0;
  for (const [key] of specs) {
    const x = m?.[key];
    $("#" + key + " b").textContent =
      x == null ? "—" : key === "mouth" ? x.toFixed(2) : Math.round(100 * x);
    if (run) {
      run.series[key].push(x);
      if (run.series[key].length > 100) run.series[key].shift();
    }
  }
  redraw();
  if (run && run.logged === m.events.at(-1)) return;
  const log = $("#log");
  log.replaceChildren();
  if (!m?.events.length)
    log.innerHTML =
      '<div class="empty"><i data-i="pulse"></i>No events yet. Start a session to see activity.</div>';
  else {
    run.logged = m.events.at(-1);
    for (const e of m.events.slice(-20).reverse()) {
      const row = element("div", "", "row");
      row.append(element("time", clock(e.timeMs)), element("span", e.type));
      log.append(row);
    }
  }
  icons(log);
}
function stop(message, open = true) {
  const run = current;
  if (!run) return;
  current = null;
  clearInterval(run.timer);
  clearTimeout(run.timeout);
  run.worker?.terminate();
  run.stream?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  video.classList.remove("active");
  if (run.ready && run.monitor.time > 0) {
    last = { date: run.date, demo: run.demo, ...run.monitor.report() };
    sessions.unshift(last);
    sessions.length = Math.min(sessions.length, 20);
    save();
    if (open) report(last);
  }
  controls(false);
  render(null, message);
}
function tick(run, time, sample) {
  if (current !== run || time < run.monitor.time) return;
  run.signal = sample;
  if (run.monitor.update(time, sample)) tone();
  render(run);
}
function simulate(run) {
  const time = run.monitor.time + 100,
    s = time / 1000;
  const closed = (s > 4.1 && s < 4.3) || (s >= 9 && s < 10.6) || (s > 16.8 && s < 17);
  // Partially lowered eyelids first, so the model can warn before a full closure.
  const eye = closed ? 0.04 : s >= 6.3 && s < 9 ? 0.20 : 0.31 + 0.012 * Math.cos(s * 5);
  run.turn = 0.23 * Math.sin(0.6 * s);
  tick(
    run,
    time,
    s > 14 && s < 15
      ? null
      : { left: eye, right: eye, mouth: s > 11 && s < 13.5 ? 0.69 : 0.08 + 0.02 * Math.sin(3 * s) },
  );
  if (time >= 20000) stop("Demo complete · View your report below");
}
function start(demo) {
  if (current) return;
  try {
    if (sound) enableAudio();
  } catch {}
  const run = (current = {
    demo,
    monitor: new Monitor(),
    date: new Date().toISOString(),
    series: { eye: [], mouth: [], share: [] },
    logged: null,
  });
  controls(true);
  render(run);
  if (demo) {
    run.ready = true;
    run.start = performance.now();
    run.timer = setInterval(() => simulate(run), 100);
    return;
  }
  $("#status").textContent = "Starting";
  $("#tip").textContent = "Loading the face model…";
  const fail = (message) => {
    if (current === run) stop(message, false);
  };
  if (!navigator.mediaDevices?.getUserMedia)
    return fail("Camera access needs localhost or HTTPS. You can still try the demo.");
  run.timeout = setTimeout(() => fail("Model load timed out. Check setup or try the demo."), 20000);
  try {
    run.worker = new Worker("./worker.js");
  } catch {
    return fail("Browser worker unavailable. Try the demo.");
  }
  run.worker.onerror = () => fail("Face tracking failed. Reload or try the demo.");
  run.worker.onmessage = async ({ data }) => {
    if (current !== run) return;
    if (data.error) return fail("Face model unavailable. Run python -m backend.prepare or try the demo.");
    if (data.ready) {
      clearTimeout(run.timeout);
      $("#tip").textContent = "Allow camera access to start";
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            facingMode: "user",
            frameRate: { ideal: 15 },
          },
          audio: false,
        });
        if (current !== run) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        run.stream = stream;
        stream.getVideoTracks()[0].onended = () => fail("Camera disconnected");
        video.srcObject = stream;
        await video.play();
        if (current !== run) return;
        run.live = run.ready = true;
        video.classList.add("active");
        controls(true, true);
        run.start = performance.now();
        run.timer = setInterval(async () => {
          const t = Math.floor(performance.now() - run.start);
          if (t - run.monitor.time > LIVE_TIMEOUT) {
            // A stalled worker is different from a fresh frame with no usable face.
            if (run.pending) run.trackingDelayed = true;
            run.faces = null;
            tick(run, t, null);
          }
          if (run.pending || video.readyState < 2 || run.lastFrame === video.currentTime) return;
          run.lastFrame = video.currentTime;
          run.pending = true;
          try {
            const frame = await createImageBitmap(video);
            if (current !== run) {
              frame.close();
              return;
            }
            run.worker.postMessage({ frame, time: t }, [frame]);
          } catch {
            fail("Unable to read camera frames. Try the demo.");
          }
        }, 80);
      } catch {
        fail("Camera unavailable. Check permissions or try the demo.");
      }
    } else {
      run.pending = false;
      const t = Math.floor(performance.now() - run.start);
      // Never turn a late reply into an apparently current reading, even if
      // it arrived between watchdog ticks.
      if (data.time < run.monitor.time || t - data.time > LIVE_TIMEOUT) {
        run.trackingDelayed = true;
        run.faces = null;
        tick(run, t, null);
        return;
      }
      run.trackingDelayed = false;
      run.faces = data.faces;
      tick(run, data.time, measure(data.faces, video.videoWidth, video.videoHeight));
    }
  };
  run.worker.postMessage({ init: true });
}
$("#start").onclick = () => start(false);
$("#demo").onclick = () => start(true);
$("#end").onclick = () => stop("Session ended");
$("#reset").onclick = () => {
  current.monitor.recalibrate();
  render(current);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop("Session stopped while the tab was hidden", false);
});
window.addEventListener("pagehide", () => stop("Session ended", false));
window.addEventListener("resize", redraw);
render(null);

// A shareable, silent demo link never requests the camera.
if (location.hash === "#demo") {
  $("#sound").click();
  start(true);
}
