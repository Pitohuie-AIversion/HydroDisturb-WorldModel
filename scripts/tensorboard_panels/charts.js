const number = (value) => Number(value.toPrecision(4)).toLocaleString("en-US", {maximumSignificantDigits: 4});
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function plotArea(canvas) {
  return {left: 69, right: canvas.clientWidth - 18, top: 13, bottom: canvas.clientHeight - 41};
}

function contains({left, right, top, bottom}, {x, y}) {
  return x >= left && x <= right && y >= top && y <= bottom;
}

function tickSize(span) {
  const rough = span / 4;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  return magnitude * ([1, 2, 5, 10].find((size) => size * magnitude >= rough) ?? 10);
}

export function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function drawChart(container, series, tag) {
  const lines = series.map((line) => ({
    ...line,
    rows: line.rows.filter((row) => Number.isFinite(row[1])).sort((a, b) => a[1] - b[1]),
  })).filter(({rows}) => rows.some((row) => Number.isFinite(row[2])));
  const points = lines.flatMap((line) => line.rows.filter((row) => Number.isFinite(row[2])));
  if (!points.length) {
    container.append(element("p", "notice", "暂无有效数值"));
    return;
  }
  const bounds = points.reduce(([x0, x1, y0, y1], [, x, y]) => [
    Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y),
  ], [Infinity, -Infinity, Infinity, -Infinity]);
  const [x0, x1, y0, y1] = bounds;
  const xPad = x0 === x1 ? Math.max(Math.abs(x0) * 0.03, 1) : 0;
  const yPad = y0 === y1 ? Math.max(Math.abs(y0) * 0.08, 1e-8) : (y1 - y0) * 0.08;
  const minY = y0 >= 0 ? Math.max(0, y0 - yPad) : y0 - yPad;
  const fullDomain = [x0 >= 0 ? Math.max(0, x0 - xPad) : x0 - xPad, x1 + xPad, minY, y1 + yPad];
  const plot = element("div", "plot");
  const canvas = element("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `${tag} 随优化器更新步数变化的曲线`);
  const tooltip = element("div", "tooltip");
  tooltip.hidden = true;
  const [controls, reset] = createControls(container.closest(".card"));
  const ctx = canvas.getContext("2d");
  let hoveredLegendIndex = null;
  let frame = null;
  const queuePaint = () => { frame ??= requestAnimationFrame(paint); };
  const paint = () => {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const area = plotArea(canvas);
    if (area.right <= area.left) return;
    const {domain, hover, drag} = view;
    const [minX, maxX, minY, maxY] = domain;
    const axisLabel = /^stage[12]\//.test(tag) ? "优化器更新步数 · Step" : "记录步数 · Step";
    paintGrid(ctx, area, domain, tickSize(maxY - minY), axisLabel);
    const px = (x) => area.left + (x - minX) / (maxX - minX) * (area.right - area.left);
    const py = (y) => area.bottom - (y - minY) / (maxY - minY) * (area.bottom - area.top);
    const traces = lines.map(({rows}) => rows.map(([, x, y]) => Number.isFinite(y) ? {x: px(x), y: py(y)} : null));
    const nearest = hoveredLegendIndex === null && hover && !drag && contains(area, hover)
      ? nearestTrace(traces, hover, area) : null;
    const highlightedIndex = hoveredLegendIndex ?? nearest?.index;
    Array.from(legend.children).forEach((item, index) => item.toggleAttribute("data-highlighted", index === highlightedIndex));
    tooltip.hidden = !nearest;
    ctx.save();
    ctx.beginPath();
    ctx.rect(area.left, area.top, area.right - area.left, area.bottom - area.top);
    ctx.clip();
    traces.forEach((points, index) => {
      if (index !== hoveredLegendIndex) paintLine(ctx, lines[index].color, points);
    });
    if (hoveredLegendIndex !== null) {
      paintLine(ctx, lines[hoveredLegendIndex].color, traces[hoveredLegendIndex], true);
    }
    if (nearest) {
      paintHover(ctx, area, hover, nearest.point, lines[nearest.index].color);
      tooltip.textContent = tooltipText(lines, minX + (hover.x - area.left) / (area.right - area.left) * (maxX - minX));
    }
    if (drag && hover) paintSelection(ctx, drag.start, hover);
    ctx.restore();
  };
  const view = chartViewport(canvas, fullDomain, reset, queuePaint);
  const legend = createLegend(lines, (index) => {
    hoveredLegendIndex = index;
    queuePaint();
  });
  plot.append(canvas, tooltip);
  container.append(controls, plot, legend);
  return {canvas, paint};
}

function createControls(card) {
  const controls = element("div", "chart-controls");
  controls.append(element("span", "chart-hint", "拖框或 Alt + 滚动缩放"));
  if (card) {
    const expand = element("button", "", "展开图表");
    expand.type = "button";
    expand.setAttribute("aria-expanded", "false");
    expand.addEventListener("click", () => {
      const expanded = card.classList.toggle("chart-expanded");
      expand.textContent = expanded ? "收起图表" : "展开图表";
      expand.setAttribute("aria-expanded", String(expanded));
    });
    controls.append(expand);
  }
  const reset = element("button", "", "复位缩放");
  reset.type = "button";
  reset.disabled = true;
  controls.append(reset);
  return [controls, reset];
}

function chartViewport(canvas, fullDomain, reset, repaint) {
  const view = {domain: fullDomain, hover: null, drag: null};
  const coords = (event) => {
    const rect = canvas.getBoundingClientRect();
    return {x: event.clientX - rect.left, y: event.clientY - rect.top};
  };
  const values = ({x, y}, area) => {
    const [x0, x1, y0, y1] = view.domain;
    const u = clamp((x - area.left) / (area.right - area.left), 0, 1);
    const v = clamp((area.bottom - y) / (area.bottom - area.top), 0, 1);
    return [x0 + u * (x1 - x0), y0 + v * (y1 - y0)];
  };
  const update = (domain) => {
    view.domain = [...fitRange(domain.slice(0, 2), fullDomain.slice(0, 2), 1),
      ...fitRange(domain.slice(2), fullDomain.slice(2), (fullDomain[3] - fullDomain[2]) * 1e-6)];
    reset.disabled = view.domain.every((value, index) => value === fullDomain[index]);
    repaint();
  };
  canvas.addEventListener("pointerdown", (event) => {
    const point = coords(event);
    if (event.button !== 0 || event.pointerType === "touch" || !contains(plotArea(canvas), point)) return;
    view.drag = {start: point, pointerId: event.pointerId};
    canvas.setPointerCapture(event.pointerId);
    view.hover = point;
    repaint();
  });
  canvas.addEventListener("pointermove", (event) => {
    view.hover = coords(event);
    repaint();
  });
  canvas.addEventListener("pointerleave", () => {
    if (view.drag) return;
    view.hover = null;
    repaint();
  });
  canvas.addEventListener("pointerup", (event) => {
    if (view.drag?.pointerId !== event.pointerId) return;
    const {start} = view.drag;
    const end = coords(event);
    const area = plotArea(canvas);
    view.drag = null;
    view.hover = contains(area, end) ? end : null;
    const [a, b] = values(start, area);
    const [c, d] = values(end, area);
    const x = Math.abs(end.x - start.x) >= 5 ? [Math.min(a, c), Math.max(a, c)] : view.domain.slice(0, 2);
    const y = Math.abs(end.y - start.y) >= 5 ? [Math.min(b, d), Math.max(b, d)] : view.domain.slice(2);
    update([...x, ...y]);
  });
  canvas.addEventListener("lostpointercapture", () => {
    if (!view.drag) return;
    view.drag = null;
    view.hover = null;
    repaint();
  });
  canvas.addEventListener("wheel", (event) => {
    const area = plotArea(canvas);
    const point = coords(event);
    if (!event.altKey || view.drag || !contains(area, point) || !event.deltaY) return;
    event.preventDefault();
    view.hover = point;
    const [x, y] = values(point, area);
    const factor = Math.exp(clamp(event.deltaY * (event.deltaMode === 0 ? .002 : .05), -.8, .8));
    update(view.domain.map((bound, index) => {
      const anchor = index < 2 ? x : y;
      return anchor + (bound - anchor) * factor;
    }));
  }, {passive: false});
  reset.addEventListener("click", () => update(fullDomain));
  canvas.addEventListener("dblclick", (event) => {
    if (contains(plotArea(canvas), coords(event))) update(fullDomain);
  });
  return view;
}

function fitRange([low, high], [floor, ceiling], minimum) {
  const available = ceiling - floor;
  if (high - low >= available) return [floor, ceiling];
  const span = Math.min(available, Math.max(high - low, minimum));
  if (span === available) return [floor, ceiling];
  const start = clamp(low - (span - (high - low)) / 2, floor, ceiling - span);
  return [start, start + span];
}

function createLegend(lines, onHover) {
  const legend = element("div", "legend");
  for (const [index, line] of lines.entries()) {
    const latest = line.rows.findLast((row) => Number.isFinite(row[2]));
    if (!latest) continue;
    const item = element("span");
    item.title = line.run;
    item.style.setProperty("--series", line.color);
    item.className = "legend-item";
    item.append(element("strong", "", line.label), ` · ${number(latest[2])} · Step ${latest[1].toLocaleString()}`);
    item.addEventListener("pointerenter", (event) => {
      if (event.pointerType !== "touch") onHover(index);
    });
    item.addEventListener("pointerleave", (event) => {
      if (event.pointerType !== "touch") onHover(null);
    });
    legend.append(item);
  }
  return legend;
}

function tooltipText(lines, step) {
  return lines.map((line) => {
    const nearest = line.rows.reduce((best, row) => {
      if (!Number.isFinite(row[2])) return best;
      return !best || Math.abs(row[1] - step) < Math.abs(best[1] - step) ? row : best;
    }, null);
    return `${line.label} · Step ${nearest[1].toLocaleString()} · ${number(nearest[2])}`;
  }).join("\n");
}

function nearestTrace(traces, cursor, area) {
  let closest = null;
  for (const [index, points] of traces.entries()) {
    let previous = null;
    for (const point of points) {
      const candidate = point && projectToSegment(cursor, previous ?? point, point, area);
      previous = point;
      if (!candidate) continue;
      const distance = (cursor.x - candidate.x) ** 2 + (cursor.y - candidate.y) ** 2;
      if (!closest || distance < closest.distance) closest = {index, point: candidate, distance};
    }
  }
  return closest;
}

function projectToSegment(cursor, start, end, {left, right, top, bottom}) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  let first = 0;
  let last = 1;
  for (const [origin, delta, low, high] of [[start.x, dx, left, right], [start.y, dy, top, bottom]]) {
    if (delta === 0) {
      if (origin < low || origin > high) return null;
      continue;
    }
    const a = (low - origin) / delta;
    const b = (high - origin) / delta;
    first = Math.max(first, Math.min(a, b));
    last = Math.min(last, Math.max(a, b));
  }
  if (first > last) return null;
  const lengthSquared = dx * dx + dy * dy;
  const projection = lengthSquared ? ((cursor.x - start.x) * dx + (cursor.y - start.y) * dy) / lengthSquared : 0;
  const fraction = clamp(projection, first, last);
  return {x: start.x + dx * fraction, y: start.y + dy * fraction};
}

function paintGrid(ctx, {left, right, top, bottom}, [minX, maxX, minY, maxY], yStep, axisLabel) {
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#a6b4c9";
  ctx.strokeStyle = "#2c3b50";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let tick = Math.ceil(minY / yStep); tick <= Math.floor(maxY / yStep); tick++) {
    const value = tick * yStep;
    const y = bottom - (value - minY) / (maxY - minY) * (bottom - top);
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText(number(value), left - 8, y);
  }
  ctx.textAlign = "center";
  const xStep = Math.max(1, tickSize(maxX - minX));
  for (let tick = Math.ceil(minX / xStep); tick <= Math.floor(maxX / xStep); tick++) {
    const step = tick * xStep;
    const x = left + (step - minX) / (maxX - minX) * (right - left);
    ctx.fillText(step.toLocaleString(), x, bottom + 14);
  }
  ctx.fillText(axisLabel, (left + right) / 2, bottom + 31);
}

function paintLine(ctx, color, points, highlighted = false) {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = highlighted ? 2.8 : 2;
  ctx.beginPath();
  let previous = false;
  for (const point of points) {
    if (!point) {
      previous = false;
      continue;
    }
    if (previous) ctx.lineTo(point.x, point.y);
    else ctx.moveTo(point.x, point.y);
    previous = true;
  }
  if (highlighted) {
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur = 7 * ctx.getTransform().a;
  }
  ctx.stroke();
  if (highlighted) ctx.restore();
  const radius = (points.length > 50 ? 1.25 : 2.6) + (highlighted ? 0.4 : 0);
  for (const point of points) {
    if (!point) continue;
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

function paintHover(ctx, {top, bottom}, cursor, point, color) {
  ctx.strokeStyle = "#71829a";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cursor.x, top);
  ctx.lineTo(cursor.x, bottom);
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(point.x, point.y, 4, 0, Math.PI * 2);
  ctx.fill();
}

function paintSelection(ctx, start, end) {
  ctx.fillStyle = "#79e0cc29";
  ctx.strokeStyle = "#79e0cc";
  ctx.lineWidth = 1;
  ctx.fillRect(start.x, start.y, end.x - start.x, end.y - start.y);
  ctx.strokeRect(start.x, start.y, end.x - start.x, end.y - start.y);
}
