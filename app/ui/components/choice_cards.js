export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector(".root");
  root.replaceChildren();
  root.className = data.compact ? "root compact" : "root";
  for (const item of data.items) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `card ${item.level || ""}`;
    b.setAttribute("aria-pressed", String(item.id === data.selected));
    if (item.hint) b.title = item.hint;
    for (const [tag, text] of [["i", item.icon], ["b", item.title], ["span", item.text]]) {
      if (!text) continue;
      const node = document.createElement(tag);
      node.textContent = text;
      b.append(node);
    }
    b.onclick = () => {
      root.querySelectorAll(".card").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      setTriggerValue("pick", item.id);
    };
    root.append(b);
  }
}
