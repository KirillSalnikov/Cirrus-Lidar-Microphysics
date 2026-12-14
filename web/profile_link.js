// Only initial conditions shared by the 1-D and 3-D solvers cross this link.
// In particular, never turn a cohort count into the number of real particles.
const shared = [
  "case",
  "selection",
  "seed",
  "source",
  "vertical",
  "uniform",
  "rhi_pct",
  "delta_t_k",
  "concentration_l",
  "calibrate",
  "mass_source",
  "wind_m_s",
  "settling",
  "basal",
  "prism",
  "growth",
];
export function profileLink(config, from, offset) {
  const params = new URLSearchParams({ from, offset_m: Number(offset.toFixed(8)) });
  for (const key of shared) if (config[key] != null) params.set(key, config[key]);
  if (config.boundary === "closed") params.set("wind_m_s", "0");
  if (config.median_um != null) params.set("gamma", "true");
  return (from === "column" ? "/parcel?" : "/evolution?") + params;
}
export function readProbe(query, column) {
  const messages = [
    "Начальные условия перенесены из трёхмерной пробы. В колонке используется взвешенная выборка OAP.",
  ];
  for (const key of shared) {
    if (!query.has(key)) continue;
    const value = query.get(key);
    column[key] =
      typeof column[key] === "boolean"
        ? value === "true" || value === "1"
        : typeof column[key] === "string"
          ? value
          : Number(value);
  }
  if (query.get("gamma") === "true")
    messages.push("Гамма-спектр доступен в пробе. В колонке использован спектр пролёта.");
  if (column.growth === "mesh") {
    column.growth = "facets";
    messages.push("Для быстрого расчёта колонки выбран рост по двум группам граней.");
  }
  const offset = Number(query.get("offset_m"));
  return { offset: Number.isFinite(offset) ? offset : 0, messages };
}
