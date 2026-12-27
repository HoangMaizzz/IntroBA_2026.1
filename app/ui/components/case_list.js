function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
const waited = (iso, end) => Math.max(0, ((end ? new Date(end) : new Date()) - new Date(iso)) / 60000);
const clock = (m) => (m >= 60 ? `${Math.floor(m / 60)}h ${String(Math.floor(m % 60)).padStart(2, "0")}m` : `${Math.floor(m)}m`);

export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector(".root");
  const top = root.querySelector(".list")?.scrollTop || 0;
  root.replaceChildren();
  const list = el("div", "list");
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Cases");
  const clocks = [];
  for (const c of data.cases) {
    const b = el("button", `case ${c.decision}`);
    b.type = "button";
    b.setAttribute("role", "option");
    b.setAttribute("aria-selected", String(c.id === data.selected));
    const a = el("span", "row"), z = el("span", "row low");
    a.append(el("b", "", c.amount), el("em", c.level ? `prio ${c.level}` : "prio", c.tag));
    const wait = el("span", "wait");
    if (c.pending) {
      const ring = el("i"), text = el("span");
      wait.append(ring, text);
      clocks.push(() => {
        const m = waited(c.created);
        ring.style.setProperty("--p", `${Math.min(100, (100 * m) / (c.sla * 60))}%`);
        wait.classList.toggle("late", m >= c.sla * 60);
        wait.title = m >= c.sla * 60 ? `Waiting longer than the ${c.sla}-hour limit` : `Limit: ${c.sla} hours`;
        text.textContent = m >= c.sla * 60 ? `${clock(m)}, late` : clock(m);
      });
    } else wait.append(el("span", "", c.status));
    z.append(el("span", "", `${c.type} · ${c.risk} risk`), wait);
    b.append(a, z, el("span", "why", c.why));
    b.onclick = () => {
      list.querySelectorAll(".case").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      setTriggerValue("pick", c.id);
    };
    b.onkeydown = (e) => {
      const to = e.key === "ArrowDown" ? b.nextElementSibling : e.key === "ArrowUp" ? b.previousElementSibling : null;
      if (to) { e.preventDefault(); to.focus(); }
    };
    list.append(b);
  }
  root.append(list);
  const tick = () => clocks.forEach((f) => f());
  tick();
  list.scrollTop = top;
  const timer = setInterval(tick, 20000);
  return () => clearInterval(timer);
}
