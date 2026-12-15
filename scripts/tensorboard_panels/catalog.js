const labels = {
  validation: "验证",
  train: "训练指标",
  step: "训练步",
  optimization: "优化器",
  timing: "耗时",
  diagnostics: "重构诊断",
  rollout: "长时预测",
  test: "测试",
  metrics: "其他指标",
};
const sectionOrder = ["validation", "step_ahead", "train", "step", "optimization", "timing", "diagnostics", "rollout", "metrics"];

export const title = (name) => labels[name] || name.replace(/^step_ahead_(\d+)$/, "预测切片 H$1");
export const stageName = (phase) => ({stage1: "Stage 1", stage2: "Stage 2", legacy: "未标记阶段"})[phase];
export const splitName = (split) => ({train: "训练", test: "测试"})[split];

function groupFor(tag) {
  const path = tag.split("/");
  const phase = /^stage[12]$/.test(path[0]) ? path.shift() : "legacy";
  if (path.length === 1) {
    const group = /^(validation|test)[_-]/.exec(path[0])?.[1] ?? "metrics";
    return [phase, group];
  }
  const [section, split, lead] = path;
  if (section === "validation" && /^H\d+$/.test(split) && path.length > 2) return [phase, section, split];
  if (section === "rollout" && ["train", "validation", "test"].includes(split) && path.length > 2) {
    return /^H\d+$/.test(lead) && path.length > 3 ? [phase, section, split, lead] : [phase, section, split];
  }
  return [phase, section];
}

function panelFor(tag) {
  // Keep the original keys so existing panel links still land on the same charts.
  const [phase, section, qualifier, lead] = groupFor(tag);
  const sections = [section, qualifier, lead].filter(Boolean);
  const key = [phase, ...sections].join("/");
  if (section === "rollout") {
    const split = ["test", "validation"].includes(qualifier) ? "test" : "train";
    const labels = qualifier === "validation" ? [section, qualifier, lead] : [section, lead];
    return {key, phase, split, sections: labels.filter(Boolean)};
  }
  const validationDiagnostic = section === "diagnostics" || /^step_ahead_\d+$/.test(section);
  const split = ["validation", "test"].includes(section) || validationDiagnostic ? "test" : "train";
  return {key, phase, split, sections: validationDiagnostic ? ["validation", ...sections] : sections};
}

export function groupTags(scalars, images, runs) {
  const entries = new Map();
  for (const [type, source] of [["scalars", scalars], ["images", images]]) {
    for (const run of runs) {
      for (const tag of Object.keys(source[run] ?? {})) {
        const key = `${type}:${tag}`;
        if (!entries.has(key)) entries.set(key, {tag, type, runs: []});
        entries.get(key).runs.push(run);
      }
    }
  }
  const panels = new Map();
  const compare = (a, b) => a.localeCompare(b, "en", {numeric: true});
  for (const entry of entries.values()) {
    const {key, ...panel} = panelFor(entry.tag);
    if (!panels.has(key)) panels.set(key, {...panel, entries: []});
    panels.get(key).entries.push(entry);
  }
  for (const panel of panels.values()) {
    panel.entries.sort((a, b) => compare(b.type, a.type) || compare(a.tag, b.tag));
  }
  const rank = (panel) => {
    const index = sectionOrder.indexOf(panel.sections[0].replace(/^step_ahead_\d+$/, "step_ahead"));
    return index < 0 ? sectionOrder.length : index;
  };
  return new Map([...panels.entries()].sort(([a, first], [b, second]) =>
    compare(first.phase, second.phase) || compare(second.split, first.split) ||
    rank(first) - rank(second) || compare(first.sections.join("/"), second.sections.join("/")) || compare(a, b)));
}

export function metricTitle(tag) {
  const parts = tag.split("/");
  const metric = parts.at(-1).replace(/_m_s$/, " [m/s]").replace(/_pa$/, " [Pa]")
    .replace(/_s_inv$/, " [s⁻¹]").replaceAll("_", " ").replace(/\brmse\b/g, "RMSE");
  const kind = {forecast: "模型", persistence_same_b: "持平基线"}[parts.at(-2)];
  return kind ? `${metric} · ${kind}` : metric;
}
