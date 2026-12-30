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
  const old = root.querySelector(".list");
  const top = old?.scrollTop || 0, before = old?.dataset.selected;
  root.replaceChildren();
  const list = el("div", "list");
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Cases");
  list.dataset.selected = data.selected;
  const clocks = [];
  let chosen = null;
  for (const c of data.cases) {
    const b = el("button", `case ${c.decision}`);
    b.type = "button";
    b.setAttribute("role", "option");
    b.setAttribute("aria-selected", String(c.id === data.selected));
    if (c.id === data.selected) chosen = b;
    const a = el("span", "row"), z = el("span", "row low");
    a.append(el("b", "", c.amount), c.sent ? el("em", "tag sent", "You sent this") : el("em", c.level ? `tag L${c.level}` : "tag", c.tag));
    const wait = el("span", "wait");
    if (c.pending) {
      const text = el("span");
      wait.append(text);
      clocks.push(() => {
        const m = waited(c.created);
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
  // A case opened from another page can be far down the list, so bring it into view without moving the page.
  if (chosen && before !== data.selected) {
    const a = list.getBoundingClientRect(), z = chosen.getBoundingClientRect();
    if (z.top < a.top || z.bottom > a.bottom) list.scrollTop += z.top - a.top - (a.height - z.height) / 2;
  }
  const timer = setInterval(tick, 20000);
  return () => clearInterval(timer);
}
