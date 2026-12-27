const LO = -5; // 0.001 %
const pos = (p) => (100 * (Math.log10(Math.min(1, Math.max(p, 10 ** LO))) - LO)) / -LO;
const pct = (p) => (p >= 0.995 ? ">99%" : p >= 0.1 ? `${(p * 100).toFixed(0)}%` : p >= 0.01 ? `${(p * 100).toFixed(1)}%` : p >= 0.0001 ? `${(p * 100).toFixed(2)}%` : "<0.01%");
const thr = (p) => `${+(p * 100).toPrecision(2)}%`;

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".root");
  const r = pos(data.review), b = pos(data.block);
  if (!root.firstChild) {
    root.innerHTML = '<div class="wrap"><div class="pin"><b></b></div><div class="scale"><i class="approve"><span>Approve</span></i>' +
      '<i class="review"><span>Review</span></i><i class="block"><span>Block</span></i></div><div class="ticks"></div></div>';
    root.querySelector(".pin").style.left = "0%";
    root.offsetWidth; // start the marker from the safe end
  }
  const [a, m, z] = root.querySelectorAll(".scale i");
  a.style.width = `${r}%`;
  m.style.width = `${b - r}%`;
  z.style.width = `${100 - b}%`;
  const pin = root.querySelector(".pin"), x = pos(data.p);
  pin.style.left = `${x}%`;
  pin.classList.toggle("left", x < 6);
  pin.classList.toggle("right", x > 94);
  pin.firstChild.textContent = pct(data.p);
  const ticks = root.querySelector(".ticks");
  ticks.replaceChildren();
  for (const [at, text] of [[0, "0.001%"], [r, thr(data.review)], [b, thr(data.block)], [100, "100%"]]) {
    const t = document.createElement("span");
    t.style.left = `${at}%`;
    t.textContent = text;
    ticks.append(t);
  }
  root.setAttribute("role", "img");
  root.setAttribute("aria-label", `Fraud probability ${pct(data.p)}. Review starts at ${thr(data.review)}, block at ${thr(data.block)}.`);
}
