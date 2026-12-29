import { vertices, triangles } from "./mesh.mjs";

const paths = {
  scan: "M3 8V5a2 2 0 012-2h3 M16 3h3a2 2 0 012 2v3 M3 16v3a2 2 0 002 2h3 M16 21h3a2 2 0 002-2v-3 M4 12h16",
  history: "M3 5v5h5 M3 10a9 9 0 119 11 9 9 0 01-8-5 M12 7v5l3 2",
  help: "M22 12a10 10 0 11-20 0 10 10 0 1120 0 M9 9a3 3 0 116 0c0 2-3 2-3 5 M12 17v.1",
  volume: "M3 9h4l5-4v14l-5-4H3z M16 9q3 3 0 6 M19 6q6 6 0 12",
  muted: "M3 9h4l5-4v14l-5-4H3z M16 10l5 5m0-5-5 5",
  camera:
    "M4 6h4l1.5-2h5L16 6h4q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V8q0-2 2-2 M16 13a4 4 0 11-8 0 4 4 0 118 0",
  play: "M6 4l13 8-13 8z",
  stop: "M5 5h14v14H5z",
  x: "M6 6l12 12M6 18 18 6",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  report: "M5 3h10l4 4v14H5z M9 16h6m-6-4h6m-6-4h2",
  lock: "M5 10h14v11H5z M8 10V7a4 4 0 118 0v3 M12 14v3",
  eye: "M2 12Q12-3 22 12 12 27 2 12 M15 12a3 3 0 11-6 0 3 3 0 116 0",
  mouth: "M2 12Q8 5 12 8Q16 5 22 12Q12 23 2 12 M3 12h18",
  timer: "M20 14a8 8 0 11-16 0 8 8 0 1116 0 M10 2h4 M12 14l3-4 M18 7l2-2",
};
export function icons(root = document) {
  for (const i of root.querySelectorAll("[data-i]")) {
    i.innerHTML =
      '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
      paths[i.dataset.i] +
      '"/></svg>';
  }
}

function surface(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    scale = Math.min(2, devicePixelRatio);
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.globalAlpha = 1;
  ctx.shadowBlur = 0;
  ctx.setLineDash([]);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}
const eyeLoops = [
  [33, 160, 158, 133, 153, 144],
  [362, 385, 387, 263, 373, 380],
];
const mouthLoop = [78, 81, 13, 311, 308, 402, 14, 178];
function trace(ctx, arr) {
  ctx.beginPath();
  for (const [x, y] of arr) ctx.lineTo(x, y);
  ctx.closePath();
  ctx.stroke();
}
export function draw(canvas, live, sample, faces, video, turn = 0.28) {
  const [ctx, w, h] = surface(canvas);
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "#78e5ff";
  if (live) {
    if (!sample || !faces || !video.videoWidth) return;
    const width = video.videoWidth,
      height = video.videoHeight,
      scale = Math.max(w / width, h / height);
    for (const loop of [...eyeLoops, mouthLoop]) {
      trace(
        ctx,
        loop.map((i) => [
          w / 2 + (0.5 - faces[0][i].x) * width * scale,
          h / 2 + (faces[0][i].y - 0.5) * height * scale,
        ]),
      );
    }
    return;
  }
  const s = Math.min(w / 24, h / (w < 440 ? 27 : 25));
  ctx.translate(w / 2, h * 0.445);
  for (const a of [-1, 1])
    for (const b of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(a * 8.6 * s, b * 9.5 * s);
      ctx.lineTo(a * 10 * s, b * 9.5 * s);
      ctx.lineTo(a * 10 * s, b * 8.1 * s);
      ctx.stroke();
    }
  const points = vertices.map(([x, y, z]) => {
    if (sample && Math.abs(y - 2.65) < 0.95 && Math.abs(Math.abs(x) - 3.2) < 1.6 && sample.left < 0.29)
      y = 2.65 + (y - 2.65) * Math.max(0.08, (sample.left - 0.04) / 0.25);
    if (sample?.mouth > 0.5 && y < -2 && Math.abs(x) < 3)
      y -= Math.min(1, -y - 2) * Math.max(0, 1 - Math.abs(y + 3) / 4);
    return [s * (x * Math.cos(turn) + (z - 1.6) * Math.sin(turn)), s * (-y - 0.5 + z * 0.032)];
  });
  const glow = ctx.createLinearGradient(-8 * s, -3 * s, 8 * s, 4 * s);
  glow.addColorStop(0, "#338cff");
  glow.addColorStop(0.64, "#65ecff");
  glow.addColorStop(1, "#478fff");
  ctx.lineWidth = 0.6;
  ctx.fillStyle = ctx.strokeStyle = glow;
  for (const ids of triangles) {
    const p = ids.map((i) => points[i]);
    ctx.globalAlpha = 0.22;
    trace(ctx, p);
    ctx.globalAlpha = 0.015 + Math.abs(Math.sin(ids[1] * 40)) * 0.075;
    ctx.fill();
  }
  ctx.globalAlpha = 0.96;
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(x, y, s * 0.073, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.strokeStyle = "#a1f6ff";
  ctx.lineWidth = 1.5;
  ctx.shadowColor = "#51dfff";
  ctx.shadowBlur = 9;
  for (const loop of [...eyeLoops, mouthLoop])
    trace(
      ctx,
      loop.map((i) => points[i]),
    );
}
export function chart(canvas, values, color) {
  const [ctx, w, h] = surface(canvas);
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = color;
  if (!values.some((x) => x != null)) {
    ctx.setLineDash([3, 5]);
    ctx.globalAlpha = 0.5;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    return;
  }
  let move = true;
  ctx.beginPath();
  values.forEach((v, i) => {
    if (v == null) {
      move = true;
      return;
    }
    ctx[move ? "moveTo" : "lineTo"]((w * (i + 1)) / values.length, h - 5 - (h - 10) * Math.min(1, v));
    move = false;
  });
  ctx.stroke();
}
