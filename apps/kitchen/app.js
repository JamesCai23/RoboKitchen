"use strict";
const $ = (x) => document.getElementById(x);
const scene = $("scene"),
  ctx = scene.getContext("2d", { alpha: false });
const presets = [...document.querySelectorAll("[data-view]")];
let ws,
  meta,
  last = 0,
  pending,
  painting = false,
  mode = "force",
  noticeTimer,
  warningAt = 0;
let drag = null,
  moveX = 0,
  moveY = 0,
  dirty = false,
  depth = 0;
const keys = new Set(),
  pointers = new Map();
const clamp = (a, min, max) => Math.max(min, Math.min(max, a));
const send = (...cmd) => {
  if (ws?.readyState === 1) ws.send(JSON.stringify(cmd));
};
function notice(text, ms = 1800) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), ms);
}
function status(text, ok = false) {
  if ($("live").textContent !== text) $("live").textContent = text;
  $("live").classList.toggle("ok", ok);
}
function update(m) {
  last = performance.now();
  $("splash").hidden = true;
  status(m.paused ? "Paused" : "Live", !m.paused);
  $("stats").textContent = Math.round(m.fps) + " FPS";
  if (meta?.paused !== m.paused) {
    $("playIcon").setAttribute(
      "d",
      m.paused ? "M7 4L19 12 7 20Z" : "M8 5v14M16 5v14",
    );
    $("pause").setAttribute(
      "aria-label",
      m.paused ? "Resume simulation" : "Pause simulation",
    );
  }
  if (m.view !== meta?.view)
    presets.forEach((p) =>
      p.setAttribute("aria-current", p.dataset.view === m.view),
    );
  if (document.activeElement !== $("power")) {
    $("power").value = m.power;
    $("amount").value = m.power + " N";
  }
  $("selection").hidden = !m.name;
  if (m.name) {
    $("object").textContent = m.name
      .replace(/_[0-9_]+$/, "")
      .replaceAll("_", " ");
    $("load").textContent = m.fixed ? "Fixed" : m.force.toFixed(1) + " N";
    $("travel").textContent = m.fixed
      ? ""
      : (100 * m.travel).toFixed(1) + " cm";
  }
  if (m.appliances) showControls(m);
  meta = m;
}
async function paint() {
  if (painting) return;
  painting = true;
  try {
    while (pending) {
      const bytes = pending;
      pending = null;
      const n = new DataView(bytes).getUint32(0);
      const m = JSON.parse(
        new TextDecoder().decode(new Uint8Array(bytes, 4, n)),
      );
      const img = await createImageBitmap(
        new Blob([new Uint8Array(bytes, 4 + n)], { type: "image/jpeg" }),
      );
      ctx.drawImage(img, 0, 0, scene.width, scene.height);
      img.close();
      update(m);
    }
  } finally {
    painting = false;
  }
}
function connect() {
  if (document.hidden || (ws && ws.readyState < 2)) return;
  ws = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") +
      location.host +
      "/api/stream",
  );
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    if (!meta) $("splash").textContent = "Loading Kitchen 01 · Isaac Sim…";
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      if (performance.now() - warningAt > 1200) {
        notice("Another viewer is in control");
        warningAt = performance.now();
      }
      return;
    }
    pending = e.data;
    paint();
  };
  ws.onclose = () => {
    stop();
    status("Reconnecting");
    setTimeout(connect, 1800);
  };
}
function clearDrag() {
  if (drag?.force) send("release");
  drag = null;
  dirty = false;
  moveX = moveY = depth = 0;
  $("spot").hidden = true;
  pointers.clear();
}
function stop() {
  clearDrag();
  keys.clear();
  send("stop");
}
function select(modeName) {
  clearDrag();
  mode = modeName;
  for (const id of ["force", "look"])
    $(id).setAttribute("aria-pressed", id === mode);
  scene.classList.toggle("look", mode === "look");
  const labels = $("help").children;
  labels[2].querySelector("kbd").textContent =
    mode === "look" ? "Left drag" : "Right drag";
  labels[3].querySelector("kbd").textContent =
    mode === "look" ? "Right drag" : "Left drag";
}
function pos(e) {
  const r = scene.getBoundingClientRect();
  return [
    clamp((e.clientX - r.x) / r.width, 0, 1),
    clamp((e.clientY - r.y) / r.height, 0, 1),
  ];
}
function spot([x, y]) {
  $("spot").hidden = false;
  $("spot").style.left = 100 * x + "%";
  $("spot").style.top = 100 * y + "%";
}
function distance() {
  const [[x1, y1], [x2, y2]] = [...pointers.values()];
  return Math.hypot(x1 - x2, y1 - y2);
}
scene.oncontextmenu = (e) => e.preventDefault();
scene.onpointerdown = (e) => {
  if (e.button !== 0 && e.button !== 2) return;
  e.preventDefault();
  scene.focus();
  document.activeElement?.blur();
  scene.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size > 1) return;
  const force = (mode === "force") === (e.button === 0);
  if (force && meta?.paused) {
    notice("Resume the simulation to apply force");
    return;
  }
  drag = { id: e.pointerId, force, xy: pos(e) };
  if (force) {
    spot(drag.xy);
    send("pick", ...drag.xy);
  }
};
scene.onpointermove = (e) => {
  if (!pointers.has(e.pointerId)) return;
  const old = pointers.size === 2 ? distance() : 0;
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (old) {
    depth += clamp((old - distance()) * 0.004, -0.3, 0.3);
    return;
  }
  if (!drag || drag.id !== e.pointerId) return;
  const xy = pos(e);
  if (drag.force) {
    spot(xy);
    dirty = true;
  } else {
    moveX += (xy[0] - drag.xy[0]) * 2.1;
    moveY += (xy[1] - drag.xy[1]) * 1.35;
  }
  drag.xy = xy;
};
function finish(e) {
  pointers.delete(e.pointerId);
  if (drag?.id === e.pointerId) clearDrag();
}
scene.onpointerup = scene.onpointercancel = scene.onlostpointercapture = finish;
scene.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const dy =
      e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 300 : 1);
    depth += clamp(dy * (drag?.force ? 0.00085 : 0.0015), -0.38, 0.38);
  },
  { passive: false },
);
function controls() {
  if (moveX || moveY) {
    send("look", clamp(moveX, -1.5, 1.5), clamp(moveY, -1.5, 1.5));
    moveX = moveY = 0;
  }
  if (dirty && drag?.force) {
    send("drag", ...drag.xy);
    dirty = false;
  }
  if (depth) {
    send("wheel", clamp(depth, -0.5, 0.5));
    depth = 0;
  }
  requestAnimationFrame(controls);
}
setInterval(() => {
  if (keys.size) send("keys", [...keys]);
  if (drag?.force) send("drag", ...drag.xy);
  if (ws?.readyState === 1 && performance.now() - last > 2800) {
    status("Waiting");
    if (meta) {
      $("splash").hidden = false;
      $("splash").textContent = "Waiting for Isaac Sim…";
    }
  }
}, 140);
window.onblur = stop;
document.onvisibilitychange = () => {
  if (document.hidden) {
    stop();
    ws?.close();
  } else connect();
};
window.onkeydown = (e) => {
  if (e.target.tagName === "SELECT") return;
  if (e.altKey || e.metaKey || e.ctrlKey || $("confirm").open) return;
  const k = e.key.toLowerCase();
  if (["a", "w", "s", "d", "q", "e", "shift"].includes(k)) {
    if (!keys.has(k)) {
      keys.add(k);
      send("keys", [...keys]);
    }
    e.preventDefault();
  } else if (!e.repeat) {
    if (k === " " && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      $("pause").click();
    }
    if (k === "f") $("full").click();
    if (k === "escape") stop();
  }
};
window.onkeyup = (e) => {
  if (keys.delete(e.key.toLowerCase())) send("keys", [...keys]);
};
$("force").onclick = () => select("force");
$("look").onclick = () => select("look");
$("power").oninput = (e) => {
  $("amount").value = e.target.value + " N";
  send("power", Number(e.target.value));
};
$("power").onchange = (e) => {
  send("power", Number(e.target.value));
  e.target.blur();
};
$("pause").onclick = () => {
  clearDrag();
  send("pause");
  $("pause").blur();
};
$("reset").onclick = () => {
  stop();
  $("confirm").showModal();
};
$("yes").onclick = () => {
  send("reset");
  notice("Restoring the kitchen…", 1800);
};
$("full").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
};
presets.forEach(
  (p) =>
    (p.onclick = () => {
      clearDrag();
      send("view", p.dataset.view);
      p.blur();
      if (p.dataset.view === "drawers")
        notice("Hold a handle and scroll up to pull it toward you", 3300);
    }),
);
let station = "",
  burner = 0;
const rings = [...document.querySelectorAll("[data-gas]")];
const setValve = (name, x) => {
  if (meta?.paused) {
    notice("Resume the simulation to change controls");
    return;
  }
  send("valve", name, x);
};
function showControls(m) {
  const data = m.appliances;
  if (m.view !== "free") station = m.view;
  const isStove = station === "stove",
    isSink = station === "sink",
    cold = ["fridge", "freezer"].includes(station);
  $("controls").hidden = !(isStove || isSink || cold);
  $("burners").hidden = !isStove;
  $("plumbing").hidden = !isSink;
  $("cooler").hidden = !cold;
  if (m.view !== "free" && m.view !== meta?.view) {
    $("extra").value = [...$("extra").options].some((o) => o.value === m.view)
      ? m.view
      : "";
  }
  if (isStove) {
    // Picks may be shorter than a rendered frame.
    if (m.dial_pick && m.dial_pick[0] !== meta?.dial_pick?.[0])
      burner = m.dial_pick[1];
    rings.forEach((b, i) => {
      b.setAttribute("aria-pressed", burner === i);
      b.classList.toggle("heating", data.burners_W[i] > 5);
    });
    if (document.activeElement !== $("gas"))
      $("gas").value = 100 * data.targets["dial_" + burner];
    $("watts").value = (data.burners_W[burner] / 1000).toFixed(2) + " kW";
    $("panTemp").textContent =
      "Skillet " +
      Math.round(data.pans_C.skillet) +
      "°  ·  Wok " +
      Math.round(data.pans_C.wok) +
      "°";
  }
  if (isSink) {
    if (document.activeElement !== $("water"))
      $("water").value = 100 * data.targets.tap;
    $("rate").value = (0.06 * data.flow_ml_s).toFixed(1) + " L/min";
    $("volume").textContent = (data.volume_ml / 1000).toFixed(2) + " L";
    $("tap").textContent = data.targets.tap > 0.05 ? "Water off" : "Water on";
    $("drain").textContent = data.drain > 0.5 ? "Plug sink" : "Drain sink";
  }
  if (cold) {
    for (const k of ["fridge", "freezer"]) {
      $(k).textContent = (data.degrees[k] > 25 ? "Close " : "Open ") + k;
    }
  }
  if (
    m.name &&
    m.name in data.degrees &&
    (m.name === "tap" || m.name.startsWith("dial_"))
  ) {
    $("load").textContent = Math.round(data.degrees[m.name]) + "°";
    $("travel").textContent = "Drag up or click";
  }
}
rings.forEach(
  (b, i) =>
    (b.onclick = () => {
      burner = i;
      const key = "dial_" + i;
      setValve(key, meta.appliances.targets[key] > 0.05 ? 0 : 0.8);
      b.blur();
    }),
);
$("off").onclick = () => rings.forEach((_, i) => setValve("dial_" + i, 0));
for (const id of ["gas", "water"]) {
  const apply = (e) =>
    setValve(
      id === "gas" ? "dial_" + burner : "tap",
      Number(e.target.value) * 0.01,
    );
  $(id).oninput = apply;
  $(id).onchange = (e) => {
    apply(e);
    e.target.blur();
  };
}
$("tap").onclick = () =>
  setValve("tap", meta.appliances.targets.tap > 0.05 ? 0 : 1);
$("drain").onclick = () =>
  setValve("drain", meta.appliances.drain > 0.5 ? 0 : 1);
for (const name of ["fridge", "freezer"])
  $(name).onclick = () =>
    setValve(name, meta.appliances.degrees[name] > 25 ? 0 : 1);
$("extra").onchange = (e) => {
  if (e.target.value) {
    clearDrag();
    send("view", e.target.value);
  }
  e.target.blur();
};
connect();
controls();
