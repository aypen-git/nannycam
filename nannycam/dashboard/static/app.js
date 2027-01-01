const $ = (id) => document.getElementById(id);
const FAULTS = {
  camera: "Camera offline", detector: "Picture analysis is failing",
  speed: "This computer is too slow", sound: "No sound for crying detection",
};
const time = (s) => s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;

function show(s) {
  const bad = !s.monitoring || !s.scene_ok;
  $("state").classList.toggle("bad", bad);
  $("state").textContent = s.faults.length ? FAULTS[s.faults[0]]
    : !s.monitoring ? "Not monitoring" : !s.scene_ok ? "The picture is unreadable" : "Monitoring";
  $("why").textContent = s.camera_error || `${s.camera} · ${s.fps} pictures a second`;
  $("child").textContent = s.child ? "in view" : "not in view";
  $("adult").textContent = { present: "in view", absent: "not in view", unknown: "not sure yet" }[s.adult];
  $("alone").textContent = `${time(s.alone_seconds)} (alert at ${time(s.alert_after_seconds)})`;
  $("fill").style.width = `${Math.min(100, 100 * s.alone_seconds / s.alert_after_seconds)}%`;
  $("crying").textContent = !s.crying ? "not listening"
    : s.crying.seconds ? `heard for ${time(s.crying.seconds)}` : "none heard";
  const names = Object.entries(s.channels);
  $("channels").textContent = names.length
    ? names.map(([n, c]) => c.ok ? n : `${n}: ${c.error}`).join(", ")
    : "this page only";
  const live = $("live");
  live.src = `${live.src.split("?")[0]}?${Date.now()}`;
}

async function poll() {
  try {
    const response = await fetch("/api/status");
    if (response.status === 401) return location.reload();
    const { status, latest } = await response.json();
    if (status) show(status);
    if (latest && latest !== document.body.dataset.latest) return location.reload();
  } catch {
    $("state").textContent = "Nannycam is not running";
    $("state").classList.add("bad");
  }
}
if ($("state")) { poll(); setInterval(poll, 1500); }
