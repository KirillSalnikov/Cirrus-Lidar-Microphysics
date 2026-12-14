// Hover or keyboard focus explains the initial value. The question button
// opens the consequence first and stays open for reading on touch screens.
const text = (v) => (typeof v === "function" ? v() : v);
let number = 0,
  active,
  delay;
const tip = document.createElement("section");
tip.id = "physicalHelp";
tip.className = "physicalHelp";
tip.setAttribute("role", "tooltip");
tip.setAttribute("popover", "manual");
tip.hidden = true;
const dismiss = () => {
  clearTimeout(delay);
  if (!active) return;
  active.button.setAttribute("aria-expanded", false);
  if (tip.hidePopover && tip.matches(":popover-open")) tip.hidePopover();
  tip.hidden = true;
  active = null;
};
function place() {
  if (!active) return;
  const r = active.anchor.getBoundingClientRect();
  const gap = 10,
    w = document.documentElement.clientWidth,
    h = window.innerHeight;
  const width = tip.offsetWidth,
    height = tip.offsetHeight;
  let left = r.right + gap,
    top = r.top + (r.height - height) / 2;
  if (left + width > w - gap) {
    left = r.left - gap - width;
    if (left < gap) {
      left = (r.left + r.right - width) / 2;
      top = r.bottom + height + gap * 2 <= h || r.top < height + gap ? r.bottom + gap : r.top - gap - height;
    }
  }
  tip.style.left = Math.max(gap, Math.min(w - gap - width, left)) + "px";
  tip.style.top = Math.max(gap, Math.min(h - gap - height, top)) + "px";
}
function show(entry, impact, pinned) {
  clearTimeout(delay);
  if (active?.pinned && !pinned) return;
  if (!entry.button.isConnected || !entry.button.getClientRects().length) return;
  const { button, field, target, details, title } = entry;
  const anchor = impact ? button : field;
  const parent = target.closest("dialog") || document.body;
  if (tip.parentNode !== parent) {
    dismiss();
    parent.append(tip);
  }
  if (active) active.button.setAttribute("aria-expanded", false);
  active = { ...entry, impact, pinned, anchor };
  button.setAttribute("aria-expanded", impact);
  const { why, effect, base, condition } = details();
  tip.replaceChildren();
  const line = (tag, content) => {
    const el = document.createElement(tag);
    el.textContent = content;
    tip.append(el);
  };
  line("strong", text(title));
  if (impact) {
    line("b", "На что влияет");
    line("p", effect);
  }
  if (condition) line("em", condition);
  line("b", base ? "Почему выбрано · " + base : "Почему так");
  line("p", why);
  if (!impact) line("small", "Нажмите «?», чтобы узнать о влиянии");
  tip.hidden = false;
  if (tip.showPopover && !tip.matches(":popover-open")) tip.showPopover();
  place();
}
function later(entry, impact) {
  clearTimeout(delay);
  if (active?.pinned) return;
  if (active) dismiss();
  delay = setTimeout(() => show(entry, impact, false), impact ? 110 : 380);
}
function leave() {
  clearTimeout(delay);
  if (!active?.pinned) delay = setTimeout(dismiss, 135);
}
tip.addEventListener("pointerenter", () => clearTimeout(delay));
tip.addEventListener("pointerleave", leave);
document.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Escape" && active) {
      e.preventDefault();
      e.stopPropagation();
      dismiss();
    } else if (e.key !== "Tab" && !active?.pinned) dismiss();
  },
  true,
);
document.addEventListener(
  "pointerdown",
  (e) => {
    if (!active?.button.contains(e.target) && !tip.contains(e.target)) dismiss();
  },
  true,
);
document.addEventListener(
  "focusin",
  (e) => {
    if (active && !active.button.contains(e.target) && !active.field.contains(e.target)) dismiss();
  },
  true,
);
document.addEventListener(
  "scroll",
  (e) => {
    // Focus or keyboard navigation may scroll a control into view just
    // after pointerenter. Keep the pending explanation in that case.
    if (active && e.target !== tip) dismiss();
  },
  true,
);
window.addEventListener("resize", dismiss);
document.addEventListener("close", dismiss, true);
export function explain(
  target,
  slot,
  { title, why, effect, base = "", field = target, condition = "", related = [] },
) {
  if (target.dataset.guided) return;
  target.dataset.guided = "true";
  const button = document.createElement("button"),
    hidden = document.createElement("span");
  hidden.className = "physicalSr";
  hidden.hidden = true;
  hidden.id = "physical-note-" + ++number;
  button.className = "physicalAsk";
  button.type = "button";
  button.textContent = "?";
  button.setAttribute("aria-expanded", "false");
  button.setAttribute("aria-describedby", hidden.id);
  const details = () => ({
    why: text(why),
    effect: text(effect),
    base: text(base),
    condition: text(condition),
  });
  const entry = { target, field, title, details, button };
  const refresh = () => {
    const d = details();
    button.setAttribute("aria-label", "На что влияет · " + text(title));
    hidden.textContent = [d.condition, d.base && "Исходное значение " + d.base + ".", d.why, d.effect]
      .filter(Boolean)
      .join(" ");
    if (active?.button === button) show(entry, active.impact, active.pinned);
  };
  const existing = target.getAttribute("aria-describedby") || "";
  target.setAttribute("aria-describedby", (existing + " " + hidden.id).trim());
  for (const other of related) {
    other.dataset.guided = "true";
    other.setAttribute("aria-describedby", hidden.id);
    other.addEventListener("input", dismiss);
  }
  slot.append(button, hidden);
  refresh();
  for (const el of new Set([field, button, ...related])) {
    el.addEventListener("pointerenter", (e) => {
      if (e.pointerType !== "touch")
        later(related.includes(el) ? { ...entry, field: el } : entry, el === button);
    });
    el.addEventListener("pointerleave", leave);
  }
  const label = target.labels?.[0];
  if (label && !field.contains(label)) {
    label.addEventListener("pointerenter", (e) => {
      if (e.pointerType !== "touch") later(entry, false);
    });
    label.addEventListener("pointerleave", leave);
  }
  for (const el of [target, button, ...related]) {
    el.addEventListener("focus", () => {
      if (el.matches(":focus-visible"))
        later(related.includes(el) ? { ...entry, field: el } : entry, el === button);
    });
    el.addEventListener("blur", () => {
      if (active?.pinned) dismiss();
      else leave();
    });
  }
  target.addEventListener("input", dismiss);
  button.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (active?.button === button && active.pinned) dismiss();
    else show(entry, true, true);
  });
  return refresh;
}
