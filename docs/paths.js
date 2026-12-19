"use strict";
const elements = Object.fromEntries(["seed", "filter", "function", "model", "status", "summary", "statements", "graph", "changes", "upstream", "aggregate"].map(id => [id, document.getElementById(id)]));
const data = window.pathData;
function predictions(item, model) { return item.predictions[`${model}_${elements.seed.value}`]; }
function correct(item, model) { return predictions(item, model).filter((target, i) => target === item.edges[i].reference).length; }
function number(target, item) { return target === item.statements.length - 1 ? "Exit" : String(target + 1); }
function populate() {
  const old = elements.function.value;
  elements.function.replaceChildren();
  data.forEach((item, index) => {
    const block = correct(item, "joint_block");
    const random = correct(item, "random");
    const mode = elements.filter.value;
    if ((mode === "helps" && block <= random) || (mode === "hurts" && block >= random) || (mode === "fails" && block === item.edges.length)) return;
    const option = document.createElement("option");
    option.value = index;
    option.textContent = `${item.path.split("/").pop()}:${item.line} · ${block}/${item.edges.length} edges`;
    elements.function.append(option);
  });
  if ([...elements.function.options].some(option => option.value === old)) elements.function.value = old;
  render();
}
function svgElement(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}
function draw(item, selected) {
  const height = item.statements.length * 50 + 30;
  const svg = svgElement("svg", {viewBox: `0 0 370 ${height}`, role: "img", "aria-label": "Predicted statement destinations, with dashed reference edges for errors"});
  const defs = svgElement("defs", {});
  ["#126451", "#b13f35", "#89968f"].forEach((color, index) => {
    const marker = svgElement("marker", {id: `arrow${index}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse"});
    marker.append(svgElement("path", {d: "M 0 0 L 10 5 L 0 10 z", fill: color}));
    defs.append(marker);
  });
  svg.append(defs);
  function edge(source, target, color, arm, dashed) {
    const y1 = source * 50 + 25, y2 = target * 50 + 25;
    const side = dashed ? -1 : 1;
    const bend = side * (48 + Math.min(95, Math.abs(target - source) * 10) + arm * 18);
    const x = 180;
    const path = svgElement("path", {d: `M ${x + side * 13} ${y1} C ${x + bend} ${y1}, ${x + bend} ${y2}, ${x + side * 13} ${y2}`, fill: "none", stroke: color, "stroke-width": 2, "marker-end": `url(#arrow${dashed ? 2 : color === "#126451" ? 0 : 1})`});
    if (dashed) path.setAttribute("stroke-dasharray", "5 4");
    const title = svgElement("title", {});
    title.textContent = `${number(source, item)} ${arm === 1 ? "false" : "next / true"} → ${number(target, item)}`;
    path.append(title);
    svg.append(path);
  }
  item.edges.forEach((entry, i) => {
    const ok = selected[i] === entry.reference;
    if (!ok) edge(entry.source, entry.reference, "#89968f", entry.arm, true);
    edge(entry.source, selected[i], ok ? "#126451" : "#b13f35", entry.arm, false);
  });
  item.statements.forEach((_, i) => {
    svg.append(svgElement("circle", {cx: 180, cy: i * 50 + 25, r: 13, fill: "#163532"}));
    const text = svgElement("text", {x: 180, y: i * 50 + 30, "text-anchor": "middle", fill: "white", "font-size": 11});
    text.textContent = number(i, item);
    svg.append(text);
  });
  elements.graph.replaceChildren(svg);
}
function render() {
  elements.statements.replaceChildren(); elements.changes.replaceChildren(); elements.graph.replaceChildren();
  const available = elements.function.options.length;
  if (!available) { elements.status.textContent = "No functions match this filter for this seed."; elements.summary.textContent = ""; elements.upstream.removeAttribute("href"); return; }
  const item = data[Number(elements.function.value)];
  const selected = predictions(item, elements.model.value);
  const random = predictions(item, "random"), block = predictions(item, "joint_block");
  const gained = item.edges.filter((e, i) => block[i] === e.reference && random[i] !== e.reference).length;
  const lost = item.edges.filter((e, i) => random[i] === e.reference && block[i] !== e.reference).length;
  elements.status.textContent = `${correct(item, elements.model.value)}/${item.edges.length} correct edges · ${gained} corrected and ${lost} broken by block pretraining versus random · ${available} matching functions`;
  elements.summary.textContent = `${item.path}, starting at upstream line ${item.line}. ${correct(item, elements.model.value) === item.edges.length ? "The selected graph is fully correct." : "The selected graph still contains errors."}`;
  elements.upstream.href = `https://github.com/urllib3/urllib3/blob/${item.commit}/${item.path}#L${item.line}`;
  item.statements.forEach(statement => {
    const li = document.createElement("li");
    li.textContent = statement.text;
    if (statement.line) { const small = document.createElement("small"); small.textContent = `Upstream line ${statement.line}`; li.append(small); }
    elements.statements.append(li);
  });
  item.edges.forEach((entry, i) => {
    if (random[i] === block[i]) return;
    const effect = block[i] === entry.reference ? "Corrected" : random[i] === entry.reference ? "Broken" : "Still wrong";
    const tr = document.createElement("tr"); tr.dataset.effect = effect;
    [number(entry.source, item), entry.arm === 1 ? "False" : "Next / true", number(entry.reference, item), number(random[i], item), number(block[i], item), effect].forEach(value => { const td = document.createElement("td"); td.textContent = value; tr.append(td); });
    elements.changes.append(tr);
  });
  if (!elements.changes.children.length) { const tr = document.createElement("tr"); const td = document.createElement("td"); td.colSpan = 6; td.textContent = "No destinations changed between random and block pretraining."; tr.append(td); elements.changes.append(tr); }
  const countGraphs = model => data.filter(example => correct(example, model) === example.edges.length).length;
  elements.aggregate.textContent = `Seed ${elements.seed.value}, all 37 functions: random ${countGraphs("random")} complete graphs; keyword ${countGraphs("next_keyword")}; block ${countGraphs("joint_block")}; shuffled ${countGraphs("shuffled_indent")}.`;
  draw(item, selected);
}
elements.seed.addEventListener("change", populate);
elements.filter.addEventListener("change", populate);
elements.function.addEventListener("change", render);
elements.model.addEventListener("change", render);
populate();
