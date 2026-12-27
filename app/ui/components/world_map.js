const NS = "http://www.w3.org/2000/svg";
const GATES = [
  ["AUTO_APPROVE", "Approved", "✓", "No friction for the customer"],
  ["MANUAL_REVIEW", "To an analyst", "!", "Held until a person decides"],
  ["AUTO_BLOCK", "Blocked", "✕", "Declined on the spot"],
];
const COLOR = { AUTO_APPROVE: "#2fb878", MANUAL_REVIEW: "#f2ae2b", AUTO_BLOCK: "#ee5a59" };
const usd = (v) => "$" + Math.round(v).toLocaleString("en-US");
const quiet = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
function svg(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function drawWorld(host, used) {
  const map = svg("svg", { viewBox: `0 0 ${WORLD.width} ${WORLD.height}`, class: "world", role: "img" }, host);
  svg("path", { d: WORLD.land, class: "land" }, map);
  for (const [code, d] of Object.entries(WORLD.countries))
    svg("path", { d, class: used.has(code) ? "land used" : "land" }, map);
  return map;
}
function arc(a, b) {
  const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return `M${a[0]} ${a[1]}Q${mx} ${my - Math.min(110, len * 0.32)} ${b[0]} ${b[1]}`;
}

function route(root, d) {
  root.className = "root route";
  const map = drawWorld(root, new Set([d.billing, d.shipping, d.ip]));
  map.setAttribute("aria-label", `Billing ${d.billing}, shipping ${d.shipping}, IP address ${d.ip}`);
  const at = (c) => WORLD.points[c];
  const places = new Map();
  for (const [what, c] of [["Billing", d.billing], ["Shipping", d.shipping], ["IP", d.ip]])
    places.set(c, [...(places.get(c) || []), what]);
  const pts = [...places.keys()].filter(at).map(at);
  if (pts.length) {
    // Zoom to the countries in play, but keep enough of the world to recognise where it is.
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const w = Math.min(1000, Math.max(330, (Math.max(...xs) - Math.min(...xs)) * 1.55)), h = w * 0.42;
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
    const x = Math.max(0, Math.min(1000 - w, cx - w / 2)), y = Math.max(-20, Math.min(WORLD.height + 20 - h, cy - h * 0.56));
    map.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
    const k = w / (root.clientWidth || 420); // map units per pixel, so labels stay readable
    const line = (from, to, cls) => {
      if (from === to || !at(from) || !at(to)) return;
      const p = svg("path", { d: arc(at(from), at(to)), class: `arc ${cls}`, "stroke-width": 2.4 * k }, map);
      const n = p.getTotalLength();
      p.style.setProperty("--n", n);
      p.style.strokeDasharray = n;
    };
    line(d.ip, d.billing, "ip");
    line(d.billing, d.shipping, "ship");
    for (const [c, what] of places) {
      if (!at(c)) continue;
      const [px, py] = at(c);
      svg("circle", { cx: px, cy: py, r: 4.5 * k, class: "pin" }, map);
      const t = svg("text", { x: px, y: py + 20 * k, "font-size": 13 * k, "text-anchor": "middle" }, map);
      t.textContent = `${c} · ${what.join(" + ")}`;
    }
  }
  const same = d.ip === d.billing;
  root.append(el("p", "note", !at(d.ip) ? "The IP address has no known location."
    : same ? `IP address in the billing country, ${Math.round(d.km).toLocaleString("en-US")} km from the billing address.`
    : `IP address ${Math.round(d.km).toLocaleString("en-US")} km from the billing address, in another country.`));
}

function flow(root, d, pick) {
  root.className = "root flow";
  const list = d.payments;
  const stage = el("div", "stage"), mapBox = el("div", "map"), gates = el("div", "gates"), tape = el("div", "tape");
  const bar = el("div", "bar"), play = el("button", "play", "Pause");
  play.type = "button";
  const status = el("span", "status", "");
  bar.append(play, status);
  const map = drawWorld(mapBox, new Set(list.map((p) => p.billing)));
  map.setAttribute("aria-label", "World map. Payments leave the customer's country and end at approve, review or block.");
  const air = svg("svg", { class: "air", "aria-hidden": "true" });
  stage.append(mapBox, gates, air);
  root.append(stage, bar, tape);

  const count = {}, box = {};
  let only = null, i = 0, timer = 0, paused = false;
  for (const [key, name, icon, note] of GATES) {
    const g = el("button", `gate ${key}`);
    g.type = "button";
    g.setAttribute("aria-pressed", "false");
    g.title = `Show only: ${name.toLowerCase()}`;
    const head = el("span", "name");
    head.append(el("i", "", icon), document.createTextNode(name));
    count[key] = el("b", "", "0");
    g.append(head, count[key], el("small", "", note));
    g.onclick = () => {
      only = only === key ? null : key;
      for (const b of gates.children) b.setAttribute("aria-pressed", String(b === g && only === key));
      restart();
    };
    box[key] = g;
    gates.append(g);
  }
  const showing = () => (only ? list.filter((p) => p.decision === only) : list);
  const place = (code) => {
    const s = stage.getBoundingClientRect(), m = map.getBoundingClientRect(), k = m.width / WORLD.width;
    const p = WORLD.points[code] || [500, 200];
    return [m.left - s.left + p[0] * k, m.top - s.top + p[1] * k];
  };
  const gateAt = (key) => {
    const s = stage.getBoundingClientRect(), g = box[key].getBoundingClientRect();
    return g.left - s.left > s.width / 2 ? [g.left - s.left, g.top - s.top + g.height / 2]
      : [g.left - s.left + g.width / 2, g.top - s.top];
  };
  function addTape(p) {
    const b = el("button", `slip ${p.decision}`);
    b.type = "button";
    b.title = "Open this payment in the review queue";
    b.append(el("b", "", usd(p.amount)), el("span", "", `${p.type} · ${p.billing}${p.ip !== p.billing ? ` from ${p.ip}` : ""}`),
      el("em", "", `${GATES.find((g) => g[0] === p.decision)[1]} · ${p.risk} risk`));
    b.onclick = () => pick(p.id);
    tape.prepend(b);
    while (tape.children.length > 6) tape.lastChild.remove();
  }
  function land(p) {
    count[p.decision].textContent = String(+count[p.decision].textContent + 1);
    box[p.decision].animate?.([{ filter: "brightness(1.5)" }, { filter: "none" }], 420);
    addTape(p);
  }
  function send(p) {
    const from = place(p.billing), to = gateAt(p.decision), r = 3 + Math.min(6, Math.log10(1 + p.amount));
    const g = svg("g", {}, air);
    const ring = svg("circle", { cx: from[0], cy: from[1], r: 4, class: "ring" }, g);
    ring.animate([{ r: "4px", opacity: 1 }, { r: "26px", opacity: 0 }], { duration: 900, fill: "forwards" });
    if (p.ip !== p.billing && WORLD.points[p.ip]) {
      const a = svg("path", { d: arc(place(p.ip), from), class: "foreign" }, g), n = a.getTotalLength();
      a.style.strokeDasharray = n;
      a.animate([{ strokeDashoffset: n }, { strokeDashoffset: 0 }], { duration: 600, fill: "both", easing: "ease-out" });
    }
    const way = svg("path", { d: arc(from, to), class: "way", stroke: COLOR[p.decision] }, g), n = way.getTotalLength();
    way.style.strokeDasharray = n;
    way.animate([{ strokeDashoffset: n }, { strokeDashoffset: 0 }], { duration: 1100, delay: 450, fill: "both", easing: "ease-in-out" });
    const dot = svg("circle", { r, fill: "#fff", class: "dot" }, g);
    const t0 = performance.now() + 450;
    const tick = (now) => {
      if (!g.isConnected) return;
      const x = Math.max(0, Math.min(1, (now - t0) / 1100)), e = x < 0.5 ? 2 * x * x : 1 - (2 - 2 * x) ** 2 / 2;
      const q = way.getPointAtLength(n * e);
      dot.setAttribute("cx", q.x);
      dot.setAttribute("cy", q.y);
      if (x > 0.45) dot.setAttribute("fill", COLOR[p.decision]);
      if (x < 1) return requestAnimationFrame(tick);
      land(p);
      g.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 700, fill: "forwards" }).onfinish = () => g.remove();
    };
    requestAnimationFrame(tick);
  }
  function step() {
    const now = showing();
    if (!now.length || document.hidden || !stage.isConnected) return;
    if (i >= now.length) return restart();
    send(now[i++]);
    status.textContent = `Payment ${i} of ${now.length}`;
  }
  function restart() {
    clearInterval(timer);
    air.replaceChildren();
    tape.replaceChildren();
    i = 0;
    for (const b of Object.values(count)) b.textContent = "0";
    const now = showing();
    if (quiet()) {
      now.forEach((p) => (count[p.decision].textContent = String(+count[p.decision].textContent + 1)));
      now.slice(0, 6).forEach(addTape);
      play.hidden = true;
      status.textContent = `${now.length} payments`;
      return;
    }
    if (!paused) {
      step();
      timer = setInterval(step, 950);
    }
  }
  play.onclick = () => {
    paused = !paused;
    play.textContent = paused ? "Play" : "Pause";
    clearInterval(timer);
    if (!paused) timer = setInterval(step, 950);
  };
  requestAnimationFrame(restart);
  return () => clearInterval(timer);
}

export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector(".root");
  const sign = JSON.stringify(data);
  if (root.sign === sign) return; // same payments after a rerun: let the animation go on
  root.stop?.();
  root.sign = sign;
  root.replaceChildren();
  root.stop = data.mode === "flow" ? flow(root, data, (id) => setTriggerValue("pick", id)) : void route(root, data);
}
