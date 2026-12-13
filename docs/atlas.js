const buttons = [...document.querySelectorAll("button[data-view]")];
function activate() {
  const match = buttons.find((b) => b.dataset.view === location.hash.slice(1)) || buttons[0];
  for (const button of buttons) {
    const active = button === match;
    document.getElementById(button.dataset.view).hidden = !active;
    button.setAttribute("aria-pressed", String(active));
  }
}
for (const b of buttons) {
  b.onclick = () => {
    history.replaceState(null, "", "#" + b.dataset.view);
    activate();
  };
}
activate();
addEventListener("hashchange", activate);
