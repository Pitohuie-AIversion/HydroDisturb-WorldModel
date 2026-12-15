import {drawChart, element} from "/charts.js";
import {groupTags, metricTitle, splitName, stageName, title} from "/catalog.js";

const ui = Object.fromEntries([
  "source", "refresh", "run-summary", "run-filter", "runs", "panels", "breadcrumb", "heading", "status", "selection", "cards",
].map((id) => [id, document.getElementById(id)]));
const colors = [
  "#8c9dff", "#f7b66d", "#79e0cc", "#f78fb3", "#a7cf74", "#66cfff",
  "#f2d451", "#e080f7", "#fa706f", "#34b6a4", "#dac0ff", "#83bc45",
  "#f4904a", "#68a0f5", "#edc69d", "#d0ea88", "#ed5b9d", "#48d5e7",
  "#b78bf4", "#f59c92", "#c9d0e0", "#b4a64b", "#5cce8a", "#c28f7d",
];
const savedView = window.history.state?.panels;
const chosen = new Set(savedView?.runs);
const chartResize = new ResizeObserver((entries) => {
  for (const {target} of entries) target.paintChart();
});
let catalog = {runs: [], scalars: {}, images: {}};
let request;
let initialized = Boolean(savedView);

async function read(path, params, signal) {
  const query = params ? `?${new URLSearchParams(params)}` : "";
  const response = await fetch(`/api${path}${query}`, {signal});
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function runStyle(run) {
  const index = catalog.runs.indexOf(run);
  return {run, label: `Run ${index + 1}`, color: colors[index % colors.length]};
}

function renderRuns() {
  const search = ui["run-filter"].value.trim().toLowerCase();
  ui["run-summary"].textContent = `实验运行 ${chosen.size} / ${catalog.runs.length}`;
  const matches = catalog.runs.filter((run) => run.toLowerCase().includes(search));
  ui.runs.replaceChildren(...matches.map((run) => {
    const {label, color} = runStyle(run);
    const option = element("label", "run-option");
    const input = element("input");
    input.type = "checkbox";
    input.checked = chosen.has(run);
    input.addEventListener("change", () => {
      if (input.checked) chosen.add(run);
      else chosen.delete(run);
      render();
    });
    const name = element("span");
    const shortName = element("strong", "", label);
    shortName.style.color = color;
    name.append(shortName, ` · ${run}`);
    option.append(input, name);
    return option;
  }));
  ui.selection.replaceChildren(...catalog.runs.filter((run) => chosen.has(run)).map((run) => {
    const {label, color} = runStyle(run);
    const chip = element("span", "selected-run");
    chip.style.setProperty("--series", color);
    chip.append(element("strong", "", label), ` · ${run}`);
    return chip;
  }));
}

function expandedGroups() {
  return Array.from(ui.panels.querySelectorAll("details[open]"), (item) => item.dataset.group);
}

function renderNavigation(panels, active) {
  const expanded = new Set(ui.panels.childElementCount ? expandedGroups() : savedView?.groups);
  const activePanel = panels.get(active);
  const stages = new Map();
  const splits = new Map();
  for (const [key, panel] of panels) {
    if (!stages.has(panel.phase)) {
      const details = element("details", "phase");
      details.dataset.group = panel.phase;
      details.open = expanded.has(panel.phase) || activePanel?.phase === panel.phase;
      details.append(element("summary", "", stageName(panel.phase)));
      stages.set(panel.phase, details);
      for (const split of ["train", "test"]) {
        const splitKey = `${panel.phase}/${split}`;
        const branch = element("details", "phase-split");
        branch.dataset.group = splitKey;
        branch.open = expanded.has(splitKey) || (activePanel?.phase === panel.phase && activePanel.split === split);
        branch.append(element("summary", "", splitName(split)));
        details.append(branch);
        splits.set(splitKey, branch);
      }
    }
    const link = element("button", "panel-link");
    link.type = "button";
    link.append(element("span", "", panel.sections.map(title).join(" / ")),
      element("span", "count", `${panel.entries.length}`));
    if (key === active) link.setAttribute("aria-current", "page");
    link.addEventListener("click", () => {
      window.location.hash = new URLSearchParams({panel: key});
    });
    splits.get(`${panel.phase}/${panel.split}`).append(link);
  }
  for (const branch of splits.values()) {
    if (branch.childElementCount === 1) branch.append(element("p", "empty-split", "暂无指标"));
  }
  ui.panels.replaceChildren(...stages.values());
}

function render() {
  request?.abort();
  request = new AbortController();
  chartResize.disconnect();
  renderRuns();
  const runs = catalog.runs.filter((run) => chosen.has(run));
  const panels = groupTags(catalog.scalars, catalog.images, runs);
  const requested = new URLSearchParams(window.location.hash.slice(1)).get("panel");
  const active = panels.has(requested) ? requested : ["stage2/validation", "stage1/validation", ...panels.keys()]
    .find((key) => panels.has(key));
  renderNavigation(panels, active);
  const panel = panels.get(active);
  ui.breadcrumb.textContent = panel ? `${stageName(panel.phase)} / ${splitName(panel.split)}` : "";
  ui.heading.textContent = panel ? panel.sections.map(title).join(" / ") : "训练指标";
  if (!panel) {
    const message = chosen.size ? "所选运行还没有曲线或诊断图。" : "在实验运行中勾选要查看的运行。";
    ui.cards.replaceChildren(element("p", "notice", message));
    return;
  }
  ui.cards.replaceChildren(...panel.entries.map((entry) => createCard(entry, request.signal)));
}

function createCard(entry, signal) {
  const card = element("article", "card");
  const compareImages = entry.type === "images" && /\/xy-comparison-H001-H\d+$/.test(entry.tag);
  card.classList.toggle("comparison-card", compareImages);
  const content = element("div");
  content.textContent = "加载数据…";
  card.append(element("h2", "", metricTitle(entry.tag)), element("span", "tag", entry.tag), content);
  const route = entry.type === "scalars" ? "/data/plugin/scalars/scalars" : "/data/plugin/images/images";
  Promise.allSettled(entry.runs.map(async (run) => ({
    ...runStyle(run), rows: await read(route, {run, tag: entry.tag}, signal),
  }))).then((results) => {
    if (signal.aborted) return;
    content.replaceChildren();
    const series = results.filter((result) => result.status === "fulfilled").map((result) => result.value);
    if (series.length && entry.type === "scalars") {
      const chart = drawChart(content, series, entry.tag);
      if (chart) {
        chart.canvas.paintChart = chart.paint;
        chartResize.observe(chart.canvas);
      }
    } else if (series.length && !renderImages(content, entry.tag, series, compareImages)) {
      content.append(element("p", "notice", "暂无诊断图"));
    }
    if (series.length < results.length) content.append(element("p", "notice", "部分数据加载失败，请刷新重试。"));
  });
  return card;
}

function renderImages(content, tag, series, compare) {
  const available = series.filter(({rows}) => rows.length);
  if (!available.length) return false;
  const tiles = available.map((run) => imageTile(tag, run));
  if (compare && available.length === 1 && available[0].rows.length > 1) {
    tiles.push(imageTile(tag, available[0], 1));
  }
  if (!compare) {
    content.append(...tiles);
    return true;
  }
  const strip = element("div", "comparison-strip");
  strip.tabIndex = 0;
  strip.setAttribute("role", "region");
  strip.setAttribute("aria-label", "XY 长图横向对比");
  strip.append(...tiles);

  const toolbar = element("div", "comparison-toolbar");
  toolbar.append(element("span", "", "左右滑动对比长图"));
  if (tiles.length > 1) {
    const buttons = element("div", "comparison-buttons");
    for (const [symbol, label, direction] of [["←", "向左查看长图", -1], ["→", "向右查看长图", 1]]) {
      const button = element("button", "", symbol);
      button.type = "button";
      button.setAttribute("aria-label", label);
      button.addEventListener("click", () => {
        const distance = tiles[1].offsetLeft - tiles[0].offsetLeft;
        strip.scrollBy({left: direction * distance});
      });
      buttons.append(button);
    }
    toolbar.append(buttons);
  }
  content.append(toolbar, strip);
  return true;
}

function imageTile(tag, {run, label, rows}, initialIndex = 0) {
  const steps = rows.toSorted((a, b) => b.step - a.step);
  const select = element("select");
  select.setAttribute("aria-label", `${label} · ${tag} · 图片步数`);
  steps.forEach(({step}, index) => select.add(new Option(`Step ${step.toLocaleString()}`, index)));
  select.selectedIndex = initialIndex;
  const controls = element("div", "image-controls");
  const name = element("span", "", label);
  name.title = run;
  controls.append(name, select);
  const link = element("a");
  link.target = "_blank";
  link.rel = "noopener";
  const image = element("img", "diagnostic-image");
  image.loading = "lazy";
  link.append(image);
  const updateImage = () => {
    const {query, step} = steps[select.selectedIndex];
    link.href = `/api/data/plugin/images/individualImage?${query}`;
    image.src = link.href;
    image.alt = `${tag} · ${label} · Step ${step.toLocaleString()}`;
  };
  select.addEventListener("change", updateImage);
  updateImage();
  const tile = element("div", "image-tile");
  tile.append(controls, link);
  return tile;
}

async function refresh() {
  ui.refresh.disabled = true;
  ui.status.textContent = "正在读取 TensorBoard…";
  try {
    const [runs, scalars, images] = await Promise.all([
      read("/data/runs"), read("/data/plugin/scalars/tags"), read("/data/plugin/images/tags"),
    ]);
    catalog = {runs, scalars, images};
    for (const run of chosen) if (!runs.includes(run)) chosen.delete(run);
    if (!initialized && runs.length) {
      chosen.add(runs.at(-1));
      initialized = true;
    }
    render();
    ui.status.textContent = `已读取 ${runs.length} 个运行 · ${new Date().toLocaleTimeString("zh-CN")}`;
  } catch (error) {
    ui.status.textContent = `读取 TensorBoard 失败（${error.message}）`;
  } finally {
    ui.refresh.disabled = false;
  }
}

ui.refresh.addEventListener("click", () => {
  window.history.replaceState({panels: {runs: [...chosen], groups: expandedGroups()}}, "");
  window.location.reload();
});
ui["run-filter"].addEventListener("input", renderRuns);
window.addEventListener("hashchange", render);
fetch("/api/source").then((response) => response.text()).then((port) => {
  if (!port) return;
  ui.source.href = `http://${window.location.hostname}:${port}/#timeseries`;
  ui.source.hidden = false;
});
refresh();
