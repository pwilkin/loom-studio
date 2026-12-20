/* loom-studio frontend — state, API client, views, panels. */
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  packages: [], pkg: null,
  files: [], file: null,
  summary: null,
  command: null, graph: null,
  view: "summary",           // summary | clusters | layerGroup | nodes | kernel
  cluster: null,
  layerGroup: null,          // active identical-layer group (member grid)
  clusterFromGroup: false,   // nodes view reached via a layer group
  kernel: null, kernelGraph: null,
  variantStack: [],
  kernelStack: [],           // caller chain when drilled into func.defs
  selected: new Set(),       // bench selection (graph node ids)
  inspected: null,
  chat: [],
  bench: { prepared: null, params: {}, bufferBytes: {}, lastRun: null },
};

let view = null;             // GraphView instance

/* ---------------- API ---------------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) {
    throw new Error(data.error || `${res.status} ${path}`);
  }
  return data;
}
const getJSON = (path) => api(path);
const postJSON = (path, body) => api(path, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

function setStatus(msg, isErr) {
  const s = $("status");
  s.textContent = msg;
  s.classList.toggle("fail", !!isErr);
  s.title = msg;
  if (isErr || msg === "Ready") $("loading").hidden = true;
  if (isErr && !state.summary) {
    $("notice").textContent = msg;
    $("notice").hidden = false;
  }
}

function showModal(title, body) {
  $("modalTitle").textContent = title;
  $("modalBody").textContent = body;
  $("modal").showModal();
}
$("modalClose").addEventListener("click", () => $("modal").close());

/* ---------------- init ---------------- */
async function init() {
  view = new GraphView($("graph"));
  bindUI();
  workspace.bind();
  assistantPanel.bind();
  projects.bind();
  try {
    await projects.start();
  } catch (e) {
    setStatus("init failed: " + e.message, true);
  }
}

/* ---------------- package / file ---------------- */
const icon = name => `<svg aria-hidden="true"><use href="#${name}"/></svg>`;
const number = n => n.toLocaleString("en-US");
let requestId = 0;
let preview = null;
let summaryPage = "program";
let kernelParent = "summary";
let parentPosition = null;

function busy(message) {
  $("loading").hidden = !message;
  $("loading").textContent = message || "";
  setStatus(message || "Ready");
}

let entry = null;
let fileTrail = [];

async function loadPackage(root, listing) {
  const id = ++requestId;
  $("fileSelect").disabled = true;
  busy("Indexing project…");
  try {
    const data = listing || await getJSON("/api/files?root=" + encodeURIComponent(root));
    if (id !== requestId) return;
    if (!data.files.length) throw new Error("No Loom files in this project.");
    state.pkg = root;
    $("packageSelect").value = root;
    $("packageSelect").title = root;
    state.files = data.files;
    entry = data.entry;
    const sel = $("fileSelect");
    sel.replaceChildren();
    for (const role of ["Input","Library",""]) {
      const files = data.files.filter(f=>(f.role || "")===role);
      if (!files.length) continue;
      const group = document.createElement("optgroup");
      group.label = role==="Input" ? "Program inputs" : role==="Library" ? "Libraries" : "Loom files";
      for (const f of files) group.append(new Option(f.rel, f.path));
      sel.append(group);
    }
    const preferred = entry?.file || data.files.find(f=>f.name==="llm.loom")?.path || data.files[0].path;
    projects.remember(root);
    sel.disabled = false;
    await loadFile(preferred);
    if (data.warning && state.pkg === root) setStatus(data.warning,true);
  } catch (e) {
    if (id === requestId) {
      $("fileSelect").disabled = false;
      $("packageSelect").value = state.pkg || "";
      setStatus(e.message, true);
    }
  }
}

async function loadFile(path, navigating=false) {
  if (!navigating) fileTrail = [];
  $("fileSelect").value = path;
  $("fileSelect").title = path;
  const id = ++requestId;
  workspace.reset(navigating);
  state.file = path;
  state.summary = null;
  preview = null;
  state.command = state.graph = state.kernel = state.kernelGraph = state.inspected = null;
  state.kernelStack = [];
  state.variantStack = [];
  state.layerGroup = state.cluster = null;
  state.clusterFromGroup = false;
  state.view = "summary";
  updateViewControls();
  $("notice").hidden = true;
  state.selected.clear();
  renderBenchSelection();
  $("kernelFilter").value = "";
  $("nodeFilter").value = "";
  $("commandCount").textContent = $("kernelCount").textContent = "";
  $("commandList").replaceChildren();
  $("kernelList").replaceChildren();
  $("fileStats").replaceChildren();
  $("inspector").replaceChildren();
  if ($("srcBox")) $("srcBox").hidden = true;
  view.clear();
  $("summaryOverlay").hidden = $("sourcePage").hidden = true;
  busy("Parsing " + path.split("/").pop() + "…");
  const t0 = performance.now();
  try {
    const s = await getJSON("/api/summary?" + new URLSearchParams({file:path,root:state.pkg}));
    if (id !== requestId) return;
    const ms = Math.round(performance.now() - t0);
    state.summary = s;
    setupBenchFile(s.benchmarks || []);
    preview = (entry?.file===path && s.commands.find(c=>c.name===entry.command))
      || s.commands.find(c=>c.name===path.split("/").pop().replace(/\.loom$/,""))
      || s.commands[0];
    summaryPage = defaultPage();
    $("fileStats").innerHTML =
      `${icon("command")}${s.commandCount} commands ${icon("kernel")}${s.kernelCount} kernels
       ${icon("layers")}${s.layerMarkers.length} layer markers ${icon("clock")}${ms} ms`;
    const warning = s.dialect !== "loom" ? "Unsupported dialect: " + s.dialect
      : s.warningCount ? s.warningCount + " parse warnings" : "";
    $("notice").hidden = !warning;
    $("notice").textContent = warning;
    $("notice").title = s.warnings.join("\n");
    renderKernelList();
    renderSummaryView();
    setStatus("Ready");
    return true;
  } catch (e) {
    if (id === requestId) setStatus(e.message, true);
  }
}

function listButton(kind, name, onClick) {
  const b = document.createElement("button");
  b.className = "item " + kind;
  b.innerHTML = icon(kind) + `<span class="item-name">${escapeHtml(name)}</span>`;
  b.dataset.name = name;
  b.addEventListener("click", onClick);
  return b;
}

function renderCommandList() {
  const list = $("commandList");
  list.replaceChildren();
  $("commandCount").textContent = state.summary.commandCount;
  for (const c of state.summary.commands) {
    const d = listButton("command", c.name, () => openCommand(c.name));
    d.insertAdjacentHTML("beforeend", `<span class="count">${number(c.launchCount)}</span>`);
    d.title = `${c.name} · ${c.distinctCallees} distinct callees, lines ${c.line}–${c.endLine}`;
    list.appendChild(d);
  }
  if (!list.children.length) list.innerHTML = '<div class="empty">No commands in this file.</div>';
}

function renderKernelList() {
  if (!state.summary) return;
  const list = $("kernelList");
  const filter = $("kernelFilter").value.trim().toLowerCase();
  list.replaceChildren();
  for (const fam of state.summary.kernelFamilies) {
    for (const k of fam.kernels) {
      if (!k.toLowerCase().includes(filter)) continue;
      const d = listButton("kernel", k, e => openKernelChoice(k,e));
      const targets = state.summary.links?.["kernel:"+k];
      d.title = targets ? targets.map(t=>t.rel+" · L"+t.line).join("\n") : `${k} · ${fam.family} (${fam.count} variants)`;
      if (targets) d.insertAdjacentHTML("beforeend",icon("next"));
      d.classList.toggle("active", state.view === "kernel" && k === state.kernel);
      list.appendChild(d);
    }
  }
  $("kernelCount").textContent = list.children.length;
  if (!list.children.length) list.innerHTML = '<div class="empty">No kernels found.</div>';
}

function resetInspector() {
  state.inspected = null;
  $("tab-inspector").scrollTop = 0;
  if ($("srcBox")) $("srcBox").hidden = true;
  $("inspector").replaceChildren();
}

function inspectCommand(c, showButton, line = c.line) {
  resetInspector();
  $("inspector").innerHTML = `
    <div class="entity command">${icon("command")}Command</div>
    <h2>${escapeHtml(c.name)}</h2>
    ${showButton ? '<button id="openGraph" class="btn primary">' + icon("map") + 'Open command graph</button>' : ""}
    <h3>Properties</h3>
    <div class="kv">
      <span class="k">Launches</span><span>${number(c.launchCount)}</span>
      <span class="k">Distinct callees</span><span>${number(c.distinctCallees)}</span>
      <span class="k">Statements</span><span>${number(c.statementCount)}</span>
      <span class="k">Source lines</span><span>${c.line}–${c.endLine}</span>
    </div>`;
  if (showButton) {
    $("openGraph").onclick = () => openCommand(c.name);
    if (c.topCallees.length) {
      const details = document.createElement("details");
      details.className = "legend";
      details.innerHTML = "<summary>Top callees</summary>";
      for (const [name, count] of c.topCallees) {
        const cmd = state.summary.commands.some(other => other.name === name);
        const b = listButton(cmd ? "command" : "kernel", name,
          e => cmd ? openCommand(name) : openKernelChoice(name,e));
        b.disabled = !cmd && !state.summary.links?.["kernel:"+name] && !state.summary.kernelFamilies.some(f => f.kernels.includes(name));
        b.insertAdjacentHTML("beforeend", `<span class="count">×${count}</span>`);
        details.appendChild(b);
      }
      $("inspector").appendChild(details);
    }
  }
  showSource(c.line, c.endLine, line);
}

function showOverview(c, keepPosition = false) {
  preview = c;
  drawOverview(keepPosition);
  inspectCommand(c, true);
}

function drawOverview(keepPosition = false) {
  $("canvasHint").textContent = $("graph").clientWidth < 610
    ? "Select a command to inspect" : "Select a command · Click again to open";
  view.renderOverview(state.summary, preview, (selected, compact) => {
    showOverview(selected, true);
    activateTab("inspector");
    if (compact) panel("Right", true);
  }, (name, kernel, e) => kernel ? openKernelChoice(name,e) : openCommand(name), keepPosition);
}

function showFamilies() {
  const s = state.summary;
  const box = $("summaryOverlay");
  box.innerHTML = `<div class="row"><h2>Kernel families <span class="count">${s.kernelFamilies.length}</span></h2>
    <span class="spacer"></span><input id="familySearch" type="search" class="filter" placeholder="Find a family or kernel…" aria-label="Find a family or kernel"></div>
    <div id="families"></div>`;
  const filter = () => {
    const term = $("familySearch").value.trim().toLowerCase();
    const families = $("families");
    families.replaceChildren();
    for (const f of s.kernelFamilies) {
      const matches = f.family.toLowerCase().includes(term) ? f.kernels
        : f.kernels.filter(k => k.toLowerCase().includes(term));
      if (!matches.length) continue;
      const row = document.createElement("details");
      row.open = !!term;
      row.innerHTML = `<summary>${escapeHtml(f.family)} <span class="count">${matches.length}</span></summary>`;
      workspace.matrix(row, f);
      for (const k of matches) row.appendChild(listButton("kernel", k, e => openKernelChoice(k,e)));
      families.appendChild(row);
    }
    if (!families.children.length) families.innerHTML = '<p class="muted">No matching kernels.</p>';
  };
  $("familySearch").oninput = filter;
  filter();
}

function inspectFile(line = 1) {
  const s = state.summary;
  $("inspector").innerHTML = `<div class="entity">${icon("file")}File</div>
    <h2>${escapeHtml(s.path.split("/").pop())}</h2><p class="muted">${escapeHtml(s.path)}</p>
    <div class="kv"><span class="k">Kernels</span><span>${s.kernelCount}</span>
    <span class="k">Families</span><span>${s.kernelFamilies.length}</span>
    <span class="k">Functions</span><span>${s.funcCount}</span></div>`;
  if (s.warningCount || s.dialect !== "loom") {
    const warning = document.createElement("pre");
    warning.className = "fail small";
    warning.textContent = [$("notice").textContent, ...s.warnings].join("\n");
    $("inspector").appendChild(warning);
  }
  showSource(line, line, line);
}

function defaultPage() {
  if (preview) return "program";
  return state.summary?.kernelCount ? "families" : "source";
}

function renderSummaryView(page = summaryPage) {
  if (!state.summary) return;
  ++requestId;
  busy();
  summaryPage = page;
  state.view = "summary";
  state.command = state.graph = state.kernel = state.kernelGraph = null;
  state.kernelStack = [];
  workspace.resetCommand();
  state.selected.clear();
  renderBenchSelection();
  renderCommandList();
  resetInspector();
  view.clear();
  $("programTab").disabled = !preview;
  $("familyTab").disabled = !state.summary.kernelCount;
  $("sourceTab").classList.toggle("active", page === "source");
  $("programTab").classList.toggle("active", page === "program");
  $("familyTab").classList.toggle("active", page === "families");
  updateViewControls();
  if (page === "program") showOverview(preview);
  else {
    if (page === "families") showFamilies();
    if (page === "source" && preview) inspectCommand(preview, true);
    else inspectFile();
  }
}

async function openCommand(name) {
  if (state.summary?.links?.["command:"+name]) return followDefinition("command",name);
  const id = ++requestId;
  closeDrawers();
  busy(`Building graph for ${name}…`);
  try {
    const graph = await getJSON("/api/graph?file=" + encodeURIComponent(state.file) +
      "&command=" + encodeURIComponent(name) + "&root=" + encodeURIComponent(state.pkg));
    if (id !== requestId) return;
    workspace.resetCommand();
    state.graph = graph;
    state.command = name;
    state.selected.clear();
    renderBenchSelection();
    state.cluster = null;
    preview = state.summary.commands.find(c => c.name === name);
    renderClusters();
    setStatus("Ready");
  } catch (e) {
    if (id === requestId) setStatus(e.message, true);
  }
}

function renderClusters() {
  state.inspected = null;
  state.cluster = null;
  state.view = "clusters";
  state.layerGroup = null;
  state.clusterFromGroup = false;
  const g = state.graph;
  const units = view.layerGroupUnits(g);
  const groups = units.filter(u => u.kind === "group");
  view.renderClusters(g, units, {
    onExpand: (clusterId) => expandCluster(clusterId),
    onExpandGroup: (u) => {
      state.layerGroup = u;
      renderLayerGroup();
    },
  });
  $("viewTitle").textContent = `@${state.command} — ` +
    `${g.stats.launchCount} launches, ${g.clusters.length} layers → ` +
    `${units.length} boxes` +
    (groups.length ? ` (${groups.length} identical-layer groups)` : "");
  $("canvasHint").textContent =
    units.length ? "Click a layer or group to expand" : "No launches in this command";
  updateViewControls();
}

function renderLayerGroup() {
  state.inspected = null;
  state.view = "layerGroup";
  const g = state.graph;
  const grp = state.layerGroup;
  const units = grp.members.map(c => ({ kind: "cluster", cluster: c }));
  view.renderClusters(g, units, {
    onExpand: (clusterId) => expandCluster(clusterId, true),
    onExpandGroup: null,
  });
  $("viewTitle").textContent = `@${state.command} / ` +
    `${grp.members.length} identical ${grp.noun}` +
    (grp.type ? ` (${grp.type})` : "");
  $("canvasHint").textContent =
    "Click a layer to expand";
  updateViewControls();
}

function expandCluster(clusterId, fromGroup) {
  state.cluster = clusterId;
  state.clusterFromGroup = !!fromGroup;
  state.view = "nodes";
  state.inspected = null;
  renderNodes();
}


function renderNodes(keepPosition = false) {
  const g = state.graph;
  view.renderNodes(g, state.cluster, {
    keepPosition,
    selected: state.selected,
    highlight: $("nodeFilter").value,
    onNodeClick: (n, shift) => {
      if (shift) return toggleBenchmark(n);
      inspectNode(n);
    },
    onNodeDblClick: (n, shift) => {
      if (!shift && n.callee) openCallee(n);
    },
  });
  $("viewTitle").textContent = `@${state.command} / ${state.cluster}`;
  $("canvasHint").textContent =
    "Click to inspect · Shift-click a kernel to benchmark · Double-click to open";
  updateViewControls();
}

function followDefinition(kind, name) {
  const key = kind + ":" + name;
  const targets = state.summary.links[key];
  if (targets.length === 1) return go(targets[0]);
  showModal("Choose a definition for @" + name, "");
  for (const target of targets) {
    const button = document.createElement("button");
    button.className = "btn";
    button.textContent = target.rel + " · L" + target.line;
    button.onclick = () => { $("modal").close(); go(target); };
    $("modalBody").append(button, document.createElement("br"));
  }

  async function go(target) {
    const {file, command, graph, cluster, layerGroup, clusterFromGroup, inspected,
           kernel, kernelStack, variantStack} = state;
    fileTrail.push({
      file, view:state.view, preview:preview?.name, summaryPage, position:view.getPosition(),
      bench:state.bench, mode:$("benchMode").value,
      caller:{command, graph, cluster, layerGroup, clusterFromGroup, inspected,
              kernel, kernelStack, variantStack, selected:new Set(state.selected)},
      kernelParent, parentPosition, variant:workspace.variant, dispatch:workspace.dispatchState(),
      nodeFilter:$("nodeFilter").value, kernelFilter:$("kernelFilter").value,
    });
    if (fileTrail.length > 32) fileTrail.shift();
    if (!await loadFile(target.file, true)) return;
    if (state.summary.links?.[key]) return setStatus("The definition moved. Reopen the project.", true);
    return kind === "command" ? openCommand(name) : openKernel(name, kind === "func" ? "drill" : undefined);
  }
}

async function backToCaller() {
  const from = fileTrail.pop();
  if (!from || !await loadFile(from.file, true)) return;
  preview = state.summary.commands.find(c => c.name === from.preview) || preview;
  $("kernelFilter").value = from.kernelFilter;
  $("nodeFilter").value = from.nodeFilter;
  renderKernelList();
  if (from.view === "summary") {
    renderSummaryView(from.summaryPage);
  } else {
    Object.assign(state, from.caller, {view:from.view, bench:from.bench});
    $("benchMode").value = from.mode;
    renderCommandList();
    renderBenchSelection();
    if (from.view === "kernel") {
      kernelParent = from.kernelParent;
      parentPosition = from.parentPosition;
      const request = openKernel(state.kernel, "back", from.variant);
      const id = requestId;
      await request;
      if (requestId !== id || !state.kernelGraph) return;
    } else if (from.view === "nodes") {
      renderNodes();
      if (state.inspected) inspectNode(state.inspected);
    } else if (from.view === "layerGroup") renderLayerGroup();
    else renderClusters();
    if (from.dispatch) workspace.restoreDispatch(from.dispatch);
  }
  view.restorePosition(from.position);
}

async function openKernelChoice(name, event) {
  await openKernel(name);
  if (event?.shiftKey && state.view==="kernel" && state.kernel===name) $("kernelSweep").click();
}

async function openKernel(name, mode, variant = null) {
  const kind = mode==="drill" ? "func" : "kernel";
  if (!variant && state.summary?.links?.[kind+":"+name]) return followDefinition(kind,name);
  const id = ++requestId;
  closeDrawers();
  busy(`Loading ${name}…`);
  let kg;
  try {
    kg = await getJSON(
      "/api/kernel?file=" + encodeURIComponent(state.file) +
      "&name=" + encodeURIComponent(name) + (variant ? "&variant=" + variant.id : ""));
  } catch (e) {
    if (id === requestId) setStatus("Load failed: " + e.message, true);
    return;
  }
  if (id !== requestId) return;
  if (state.view !== "kernel") {
    kernelParent = state.view;
    parentPosition = view.getPosition();
  }
  /* Caller-chain stack for func.call click-through:
     "drill"  — opening a callee from inside a definition: push the caller
     "back"   — walking back down the stack: leave it as the caller set it
     (other)  — fresh entry (kernel list, graph double-click): reset it */
  if (mode === "drill") {
    if (state.view === "kernel" && state.kernel && state.kernel !== name) {
      state.kernelStack.push(state.kernel);
      state.variantStack.push(workspace.variant);
    } else {
      state.kernelStack = [];
      state.variantStack = [];
    }
  } else if (mode !== "back") {
    state.kernelStack = [];
  }
  if (mode!=="drill" && mode!=="back") state.variantStack=[];
  workspace.enterKernel(kg, variant);
  state.kernelGraph = kg;
  state.kernel = name;
  state.view = "kernel";
  renderKernelView();
  setStatus("Ready");
}

function renderKernelView() {
  resetInspector();
  const kg = state.kernelGraph;
  const isFunc = kg.defKind === "func";
  const rendered = view.renderKernel(kg, {
    fold: $("foldTrivial").checked,
    factor: $("factorRuns").checked,
    selected: new Set(),
    onNodeClick: (n, shift, expr) => {
      if (shift && !isFunc) return $("kernelSweep").click();
      inspectKernelNode(n, expr);
    },
    onNodeDblClick: (n) => {
      const c = nodeCallee(n);
      if (c) openKernel(c, "drill");
    },
    onRerender: () => renderKernelView(),
  });
  /* caller-chain prefix on the breadcrumb: kernel › func › … (each
     segment jumps back to that definition) */
  const crumbEl = document.getElementById("kernelCrumb");
  if (crumbEl && state.kernelStack.length) {
    for (let i = state.kernelStack.length - 1; i >= 0; i--) {
      const name = state.kernelStack[i];
      const sep = document.createElement("span");
      sep.textContent = " › ";
      sep.className = "crumb-sep";
      const b = document.createElement("button");
      b.className = "crumb-seg";
      b.textContent = name.length > 40 ? name.slice(0, 37) + "…" : name;
      b.addEventListener("click", () => {
        state.kernelStack = state.kernelStack.slice(0, i);
        const candidate=state.variantStack[i];
        state.variantStack=state.variantStack.slice(0,i);
        openKernel(name, "back",candidate);
      });
      crumbEl.insertBefore(sep, crumbEl.firstChild);
      crumbEl.insertBefore(b, sep);
    }
  }
  if (crumbEl) crumbEl.scrollLeft = crumbEl.scrollWidth;
  const foldNote = rendered && rendered.folded
    ? ` (${rendered.folded} trivial ops folded)` : "";
  const fgNote = rendered && rendered.foreachGroups
    ? ` · ${rendered.foreachGroups} foreach groups` : "";
  const rendNote = rendered && rendered.rendered !== rendered.nodeCount
    ? ` · ${rendered.rendered} rendered` : "";
  $("viewTitle").textContent =
    `${isFunc ? "function" : "kernel"} @${kg.kernel} — ` +
    `${rendered ? rendered.nodeCount : kg.stats.nodeCount} ops, ` +
    `${rendered ? rendered.edgeCount : kg.stats.edgeCount} edges ` +
    `(device body SSA)${foldNote}${fgNote}${rendNote}`;
  $("canvasHint").textContent =
    "Click to inspect · Double-click a call to open" + (isFunc ? "" : " · Shift-click to sweep this kernel");
  updateViewControls();
  // inspector: kernel overview
  const access = Object.entries(kg.bufferAccess || {})
    .map(([a, m]) => `<span class="badge ${m.join(" ")}">${a}: ${m.join("+")}</span>`)
    .join("");
  $("inspector").innerHTML = `
    <div class="kv">
      <span class="k">${isFunc ? "function" : "kernel"}</span><span>@${kg.kernel}</span>
      <span class="k">lines</span><span>${kg.line}–${kg.endLine}</span>
      ${isFunc
        ? `<span class="k">params</span><span>${kg.workloadArgs.map(a => a.name + ": " + a.type).join(", ") || "—"}</span>` +
          (kg.resultsType ? `<span class="k">returns</span><span>${escapeHtml(kg.resultsType)}</span>` : "")
        : `<span class="k">workload</span><span>${kg.workloadArgs.map(a => a.name + ": " + a.type).join(", ") || "—"}</span>
      <span class="k">launch</span><span>${kg.launchArgs.map(a => a.name + ": " + a.type).join(", ")}</span>
      <span class="k">buffers</span><span>${access || "—"}</span>`}
    </div>
    <details class="legend"><summary>Graph legend</summary>
      <p>Each box shows the result and type above the operation.</p>
      <div>${["repack","load","store","vector","scalar","control","geometry","call"].map(kind =>
        `<span class="${kind}">${kind === "scalar" ? "scalar / index" : kind}</span>`).join("")}</div>
      <p>Blue arrows show data flow. Dashed amber arrows carry values to the next iteration.
      Click a dashed violet group to see one copy.</p>
    </details>`;
  if (fileTrail.length) {
    const link=document.createElement("button");
    link.className="btn small";
    link.textContent="← "+fileTrail.at(-1).file.split("/").pop();
    link.onclick=backToCaller;
    $("inspector").prepend(link);
  }
  workspace.describeKernel(kg);
  showSource(kg.line, kg.endLine, kg.line);
}

/* ---------------- inspector ---------------- */
function markInspected() {
  const prior = $("graph").querySelector(".inspected");
  if (prior) prior.classList.remove("inspected");
  if (state.inspected) {
    const node = $("graph").querySelector(`[data-node="${CSS.escape(state.inspected.id)}"]`);
    if (node) node.classList.add("inspected");
  }
}

function openCallee(n) {
  if (n.kind === "command") openCommand(n.callee);
  else {
    workspace.rememberSite(n);
    openKernel(n.callee);
  }
}

function inspectNode(n) {
  if (n.kind==="launch") workspace.rememberSite(n);
  resetInspector();
  activateTab("inspector");
  panel("Right", true);
  state.inspected = n;
  markInspected();
  const g = state.graph;
  // find edges touching this node
  const inEdges = g.edges.filter(e => e.to === n.id);
  const outEdges = g.edges.filter(e => e.from === n.id);
  const nodeById = {};
  g.nodes.forEach(x => nodeById[x.id] = x);
  const fmtEdges = (es, dir) => es.slice(0, 12).map(e => {
    const other = nodeById[dir === "in" ? e.from : e.to];
    return `<div class="small">${dir === "in" ? "←" : "→"} ${other ? other.label : e.from}
      ${e.label ? `<span class="muted">(${e.label})</span>` : ""}</div>`;
  }).join("") + (es.length > 12 ? `<div class="muted small">… ${es.length - 12} more</div>` : "");

  const fmtIO = (list, dir) => (list || []).map(e => {
    const from = e.from ? (nodeById[e.from]?.label || e.from) : "external";
    return `<div class="small">${dir} <b>${escapeHtml(e.name)}</b>
      <span class="muted">${e.kind}${e.from ? " ← " + escapeHtml(from) : ""}</span></div>`;
  }).join("");

  let html = `<div class="kv">
    <span class="k">kind</span><span>${n.kind}</span>
    <span class="k">label</span><span>${n.label}</span>
    <span class="k">line</span><span>${n.line}</span>
    ${n.layer ? `<span class="k">cluster</span><span>${n.layer}</span>` : ""}
    ${n.region && n.region.length ? `<span class="k">regions</span><span>${n.region.join(" › ")}</span>` : ""}
    ${n.gridDesc && n.gridDesc.length ? `<span class="k">grid</span><span>${n.gridDesc.map(escapeHtml).join(", ")}</span>` : ""}
    ${n.level !== undefined ? `<span class="k">dep level</span><span>${n.level}</span>` : ""}
  </div>`;
  if (n.reads && n.reads.length) {
    html += `<h3>reads (${n.reads.length})</h3>${fmtIO(n.reads, "←")}`;
  }
  if (n.writes && n.writes.length) {
    html += `<h3>writes (${n.writes.length})</h3>${fmtIO(n.writes, "→")}`;
  }
  if (n.weights && n.weights.length) {
    html += `<h3>weights (${n.weights.length})</h3>` +
      n.weights.slice(0, 10).map(w =>
        `<div class="small">${escapeHtml(w)}</div>`).join("") +
      (n.weights.length > 10 ? `<div class="muted small">… ${n.weights.length - 10} more</div>` : "");
  }
  if (n.kind === "launch" || n.kind === "command") {
    html += `<div class="row" style="margin:8px 0">
      <button class="btn small" id="btnOpenKernel">Open ${n.kind === "command" ? "command" : "kernel"} @${escapeHtml(n.callee)}</button>
      <button class="btn small" id="btnAddSel" ${n.kind==="launch"?"":"hidden"}>${state.selected.has(n.id) ? "Remove from" : "Add to"} benchmark</button>
    </div>`;
  }
  html += `<h3>flow in (${inEdges.length})</h3>${fmtEdges(inEdges, "in")}`;
  html += `<h3>flow out (${outEdges.length})</h3>${fmtEdges(outEdges, "out")}`;
  $("inspector").innerHTML = html;
  if ($("btnOpenKernel")) {
    const targets = state.summary.links?.[(n.kind==="command"?"command:":"kernel:")+n.callee];
    if (targets) {
      const hint=document.createElement("div");
      hint.className="small definition";
      hint.textContent=targets.length===1 ? targets[0].rel+" · L"+targets[0].line : targets.length+" definitions";
      $("btnOpenKernel").parentElement.after(hint);
    }
    $("btnOpenKernel").addEventListener("click", () => openCallee(n));
  }
  if ($("btnAddSel")) $("btnAddSel").onclick = () => toggleBenchmark(n);
  workspace.guard(n.id);
  showSource(n.line - 3, n.line + 12, n.line);
}

/* callee name of a call node: from the API field, else parsed from text */
function nodeCallee(n) {
  if (n && n.callee) return n.callee;
  const m = ((n && n.text) || "").match(/@([\w.]+)/);
  return m ? m[1] : null;
}

function inspectKernelNode(n, expr) {
  resetInspector();
  state.inspected = n;
  markInspected();
  activateTab("inspector");
  panel("Right", true);
  // inlined arithmetic expression: show the expression and every source
  // line of the merged chain, and highlight the chain's line range
  let chainHtml = "";
  let hlStart = state.kernelGraph ? state.kernelGraph.line : n.line;
  let hlEnd = state.kernelGraph ? state.kernelGraph.endLine : n.line;
  if (expr) {
    const kg = state.kernelGraph;
    const byId = {};
    (kg ? kg.nodes : []).forEach(m => { byId[m.id] = m; });
    const ids = [n.id].concat(expr.ids || []);
    ids.sort((a, b) => (byId[a] ? byId[a].line : 0) -
                       (byId[b] ? byId[b].line : 0));
    const lines = ids.map(id => byId[id] ? byId[id].text : "")
      .filter(Boolean);
    const merged = (expr.ids || []).length;
    chainHtml = `
    <div class="kv">
      <span class="k">expression</span><span>${escapeHtml(expr.text)}</span>
      ${merged ? `<span class="k">chain</span><span>${merged + 1} ops merged</span>` : ""}
    </div>
    <pre class="src-line" style="background:var(--bg);padding:8px;border-radius:6px;white-space:pre-wrap">${escapeHtml(lines.join("\n"))}</pre>`;
    hlStart = expr.minLine;
    hlEnd = expr.maxLine;
  }
  const callee = nodeCallee(n);
  $("inspector").innerHTML = `
    <div class="kv">
      <span class="k">op</span><span>${n.op}</span>
      <span class="k">kind</span><span>${n.kind}</span>
      <span class="k">line</span><span>${n.line}</span>
      <span class="k">results</span><span>${n.results.join(", ") || "—"}</span>
      <span class="k">operands</span><span>${n.operands.join(", ") || "—"}</span>
      ${callee ? `<span class="k">callee</span><span>@${escapeHtml(callee)}</span>` : ""}
      ${n.region && n.region.length ? `<span class="k">regions</span><span>${n.region.join(" › ")}</span>` : ""}
    </div>
    <pre class="src-line" style="background:var(--bg);padding:8px;border-radius:6px;white-space:pre-wrap">${escapeHtml(n.text)}</pre>${chainHtml}` +
    (callee ? `<div class="row" style="margin:8px 0">
      <button class="btn small" id="btnOpenFunc">Open function @${escapeHtml(callee)}</button>
    </div>` : "");
  if ($("btnOpenFunc")) {
    $("btnOpenFunc").addEventListener("click", () => openKernel(callee, "drill"));
  }
  workspace.showOrigin(n.line);
  showSource(hlStart, hlEnd, n.line);
}

/* ---------------- source viewer ----------------
   Scrollable fragment of the WHOLE source file, lazy-loaded in chunks as
   you scroll. No line numbers; the current context's lines are
   highlighted and the selected line is marked. */
const SRC_CHUNK = 400;    // lines per fetched chunk
const SRC_LINE_H = 15;   // px per line — must match .sv-line CSS
const srcView = {
  file: null, total: 0, chunks: new Map(), pending: new Set(),
  hlStart: 0, hlEnd: 0, selLine: 0, scrollTo: 0,
  scrollEl: null, spacerEl: null, _t: null,
};

function srcEnsureDom() {
  let box = $("srcBox");
  if (!box) {
    box = document.createElement("div");
    box.id = "srcBox";
    ($("sourcePage").hidden ? $("tab-inspector") : $("sourcePage")).appendChild(box);
  }
  box.hidden = false;
  if (!srcView.scrollEl) {
    box.innerHTML = `<div class="row"><h3>${icon("code")}Source</h3>
      <form id="lineForm"><label>Line <input id="lineNumber" aria-label="Go to line" type="number" min="1" required></label></form><span class="spacer"></span>
      <button id="enlarge" title="Expand source" class="icon-btn">${icon("maximize")}</button></div>
      <div id="srcScroll"><div id="srcSpacer"></div></div>`;
    $("lineForm").onsubmit = e => {
      e.preventDefault();
      const line = $("lineNumber").valueAsNumber;
      if (state.summary && state.view === "summary" && summaryPage === "source") {
        const owner = state.summary.commands.find(c => line >= c.line && line <= c.endLine);
        if (owner) {
          preview = owner;
          inspectCommand(owner, true, line);
        } else inspectFile(line);
      } else showSource(line, line, line);
    };
    $("enlarge").onclick = () => {
      $("rightPanel").classList.toggle("wide");
      $("enlarge").title = $("rightPanel").classList.contains("wide") ? "Shrink source" : "Expand source";
    };
    srcView.scrollEl = $("srcScroll");
    srcView.spacerEl = $("srcSpacer");
    new ResizeObserver(scrollSource).observe(srcView.scrollEl);
    srcView.scrollEl.addEventListener("scroll", () => {
      clearTimeout(srcView._t);
      srcView._t = setTimeout(() => {
        const first = Math.floor(srcView.scrollEl.scrollTop / SRC_LINE_H) + 1;
        srcLoadAround(first);
      }, 120);
    });
  }
}

const srcChunkIdx = (line) => Math.floor((line - 1) / SRC_CHUNK);

async function srcLoadAround(line) {
  const file = srcView.file;
  if (!file) return;
  const want = new Set([srcChunkIdx(line), srcChunkIdx(line) - 1, srcChunkIdx(line) + 1]);
  const first = Math.floor(srcView.scrollEl.scrollTop / SRC_LINE_H) + 1;
  const visible = Math.ceil(srcView.scrollEl.clientHeight / SRC_LINE_H) + 1;
  for (let l = first; l < first + visible; l += SRC_CHUNK)
    want.add(srcChunkIdx(l));
  let changed = false;
  for (const ci of want) {
    if (ci < 0 || srcView.chunks.has(ci) || srcView.pending.has(ci)) continue;
    if (srcView.total && ci * SRC_CHUNK + 1 > srcView.total) continue;
    srcView.pending.add(ci);
    try {
      const start = ci * SRC_CHUNK + 1;
      const data = await getJSON("/api/source?file=" +
        encodeURIComponent(srcView.file) +
        `&start=${start}&end=${start + SRC_CHUNK - 1}`);
      if (file !== srcView.file) return;
      srcView.total = data.total;
      $("lineNumber").max = data.total;
      srcView.spacerEl.style.height =
        (srcView.total * SRC_LINE_H) + "px";
      srcView.chunks.set(ci, data.lines);
      changed = true;
    } catch (e) { /* chunk unavailable — leave the gap */ }
    if (file !== srcView.file) return;
    srcView.pending.delete(ci);
  }
  if (changed || srcView.renderedChunk !== srcChunkIdx(line)) srcRenderChunks();
  scrollSource();
}

function sourceLine(text) {
  const tokens = /(\/\/.*)|(@[\w.]+)|([a-z]+\.[\w.]+)|("[^"]*"|\b\d+\b)/g;
  let html = "", start = 0;
  for (const token of text.matchAll(tokens)) {
    const cls = token[1] ? "comment" : token[2] ? "sym" : token[3] ? "op" : "literal";
    html += escapeHtml(text.slice(start, token.index));
    html += `<span class="${cls}">${escapeHtml(token[0])}</span>`;
    start = token.index + token[0].length;
  }
  return html + escapeHtml(text.slice(start));
}

function srcRenderChunks() {
  const spacer = srcView.spacerEl;
  if (!spacer) return;
  [...spacer.children].forEach(c => c.remove());
  const focus = srcView.scrollTo || Math.floor(srcView.scrollEl.scrollTop / SRC_LINE_H) + 1;
  srcView.renderedChunk = srcChunkIdx(focus);
  for (const [ci, lines] of srcView.chunks) {
    if (Math.abs(ci - srcView.renderedChunk) > 1) continue;
    const div = document.createElement("div");
    div.className = "src-chunk";
    div.style.top = (ci * SRC_CHUNK * SRC_LINE_H) + "px";
    div.innerHTML = lines.map(l => {
      const cls = "sv-line" +
        (l.n >= srcView.hlStart && l.n <= srcView.hlEnd ? " hl" : "") +
        (l.n === srcView.selLine ? " hl-sel" : "");
      return `<div class="${cls}">${sourceLine(l.text) || " "}</div>`;
    }).join("");
    spacer.appendChild(div);
  }
}

async function showSource(hlStart, hlEnd, selLine) {
  srcEnsureDom();
  const candidate = workspace.variant;
  const sourceKey = candidate ? state.file + "#" + candidate.id : state.file;
  if (srcView.file !== sourceKey) {
    srcView.file = sourceKey;
    srcView.total = 0;
    srcView.chunks.clear();
    srcView.pending.clear();
    srcView.spacerEl.innerHTML = "";
    srcView.spacerEl.style.height = "0px";
    srcView.scrollEl.scrollTop = 0;
  }
  if (candidate && !srcView.total) {
    const lines = candidate.source.trimEnd().split("\n").map((text, i) => ({n:i+1,text}));
    srcView.total = lines.length;
    $("lineNumber").max = lines.length;
    srcView.spacerEl.style.height = lines.length * SRC_LINE_H + "px";
    for (let i=0; i<lines.length; i+=SRC_CHUNK)
      srcView.chunks.set(i / SRC_CHUNK, lines.slice(i, i + SRC_CHUNK));
  }
  workspace.publish();
  srcView.hlStart = hlStart;
  srcView.hlEnd = hlEnd;
  srcView.selLine = selLine;
  $("lineNumber").value = selLine;
  srcView.scrollTo = selLine || hlStart || 1;
  srcRenderChunks();               // refresh highlights on loaded chunks
  await srcLoadAround(srcView.scrollTo);
}

function scrollSource() {
  if (srcView.scrollTo && srcView.total && srcView.scrollEl.clientHeight) {
    srcView.scrollEl.scrollLeft = 0;
    srcView.scrollEl.scrollTop =
      Math.max(0, (srcView.scrollTo - 3) * SRC_LINE_H);
    srcView.scrollTo = 0;
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------------- bench panel ---------------- */
let benchRequest = 0;
function setupBenchFile(records) {
  $("authoredMode").hidden = $("authoredMode").disabled = !records.length;
  $("authoredCase").replaceChildren(new Option("All benchmarks in file", ""),
    ...records.map(r => new Option(r.name, r.name)));
  $("benchMode").value = records.length ? "authored" : "capture";
  state.bench = {prepared:null, params:{}, bufferBytes:{}, lastRun:null};
  $("benchResults").textContent = "No runs yet.";
}

function resetBench(clearArgs=true) {
  ++benchRequest;
  state.bench.prepared=null;
  $("btnRun").disabled = $("viewModule").hidden = true;
  const authored = $("benchMode").value === "authored";
  $("authoredCase").hidden = !authored;
  $("btnPrepare").disabled = !state.summary || (!authored && !state.selected.size);
  $("benchHelp").textContent = authored
    ? "Run the file’s own checks before timing. No capture needed."
    : "Each kernel runs separately with synthetic inputs. Review the sizes and reserve the GPU before running.";
  $("benchStatus").classList.remove("fail");
  $("benchStatus").textContent = "";
  if (clearArgs) $("benchArgs").replaceChildren();
  else $("benchStatus").textContent = "Prepare again to apply changes.";
}

function toggleBenchmark(n) {
  if (n.kind!=="launch") {
    inspectNode(n);
    setStatus("Open the child command to select a kernel launch.");
    return;
  }
  const add=!state.selected.has(n.id);
  if (add) {
    state.selected.add(n.id);
    if ($("benchMode").value==="authored") $("benchMode").value="capture";
  } else state.selected.delete(n.id);
  renderBenchSelection();
  setStatus((add ? "Added " : "Removed ")+n.label+" · L"+n.line+" · "+state.selected.size+" selected");
}

function renderBenchSelection() {
  workspace.publish();
  $("benchCount").textContent=state.selected.size;
  $("benchCount").hidden=!state.selected.size;
  if (state.view==="nodes") {
    for (const rect of $("graph").querySelectorAll("[data-node] .node-box.launch"))
      rect.classList.toggle("selected",state.selected.has(rect.parentElement.dataset.node));
  }
  for (const row of $("workPage").querySelectorAll("[data-launch]"))
    row.querySelector("input").checked=state.selected.has(row.dataset.launch);
  if ($("btnAddSel") && state.inspected) {
    $("btnAddSel").textContent = state.selected.has(state.inspected.id)
      ? "Remove from benchmark" : "Add to benchmark";
  }
  const box = $("benchSelection");
  $("selCount").textContent = state.selected.size;
  $("btnClearSel").disabled = !state.selected.size;
  resetBench();
  box.innerHTML = "";
  if (!state.selected.size) {
    box.textContent = $("benchMode").value==="authored" ? "Using checks in this file." :
      "Shift-click launches to select several, or choose one in Workloads & roofline.";
    return;
  }
  const g = state.graph;
  const nodeById = {};
  if (g) g.nodes.forEach(n => nodeById[n.id] = n);
  for (const id of state.selected) {
    const n = nodeById[id];
    const d = document.createElement("button");
    d.className = "item";
    d.title = "Remove " + (n?.label || id);
    d.innerHTML = `<span class="item-name">${escapeHtml(n?.label || id)}</span>
      <span class="count">L${n?.line || "?"}</span> ×`;
    d.addEventListener("click", () => toggleBenchmark(n));
    box.appendChild(d);
  }
}

async function benchPrepare() {
  const mode = $("benchMode").value;
  const authored = mode === "authored";
  if (!authored && (!state.selected.size || !state.graph)) return;
  resetBench();
  const id = benchRequest;
  $("btnPrepare").disabled=true;
  const status = $("benchStatus");
  status.classList.remove("fail");
  status.textContent="Linking project sources…";
  const record = $("authoredCase").value;
  try {
    const res = await postJSON("/api/bench/prepare", {
      root:state.pkg, file:state.file, name:$("suiteName").value || "suite1", mode,
      ...(authored ? {benchmarks:record ? [record] : undefined} : {
        command:state.command, nodeIds:[...state.selected], tokens:workspace.tokens,
        params:state.bench.params, bufferBytes:state.bench.bufferBytes
      })
    });
    if (id!==benchRequest) return;
    state.bench.prepared = res;
    const files = [...new Set(Object.values(res.linked.sources))].map(f=>f.split("/").pop());
    const count=(n,label)=>n+" "+label+(n===1?"":"s");
    const detail = count(res.cases.length,"case")+" · "+files.join(", ")+" · "+count(res.linked.helpers.length,"helper");
    renderBenchArgs(res, detail);
    $("viewModule").hidden=false;
    $("btnRun").disabled=!!res.issues.length;
    const invalid=$("benchArgs").querySelector("input:invalid");
    if (invalid && $("tab-bench").classList.contains("active")) focusBenchInput(invalid);
    setStatus(res.issues.length ? "Review benchmark inputs" : "Prepared "+res.suite,!!res.issues.length);
    refreshHistory();
  } catch (e) {
    if (id!==benchRequest) return;
    status.classList.add("fail");
    status.textContent=e.message;
    setStatus("Preparation failed",true);
  } finally { if (id===benchRequest) updatePrepareButton(); }
}

function updatePrepareButton() {
  // A new workload value can resolve missing buffer sizes on the next prepare.
  $("btnPrepare").disabled=[...$("benchArgs").querySelectorAll("input:invalid")]
    .some(field=>field.validity.badInput || !field.validity.valueMissing);
}

function focusBenchInput(field) {
  field.scrollIntoView({block:"center"});
  field.focus({preventScroll:true});
  field.select();
}

function renderBenchArgs(res, detail) {
  const box = $("benchArgs");
  box.replaceChildren();
  const groups = new Map();
  const args = new Map();
  // Overrides are keyed by kernel and argument across all its launch sites.
  for (const a of res.argInfo) {
    const key = a.kernel+"."+a.arg;
    const prior=args.get(key);
    if (!prior) args.set(key,{...a});
    else {
      if (a.source==="default") prior.source="default";
      if (a.minimum > (prior.minimum || 0)) {
        prior.minimum=a.minimum;
        prior.bytes=a.bytes;
      }
    }
  }
  for (const [key,a] of args) {
    if (!groups.has(a.kernel)) {
      const group=document.createElement("fieldset");
      const legend=document.createElement("legend");
      const lines=res.cases.filter(c=>c.kernel===a.kernel).map(c=>"L"+c.line);
      legend.textContent=[a.kernel,...lines].join(" · ");
      group.append(legend);
      groups.set(a.kernel,group);
      box.append(group);
    }
    const buffer = a.kind==="buffer";
    const row = document.createElement("label");
    row.className="small";
    row.title=key;
    const label=document.createElement("span");
    label.textContent=a.arg+" · "+(buffer ? "bytes" : a.type);
    const hint=document.createElement("small");
    label.append(hint);
    row.append(label);
    if (a.error) hint.textContent=a.error;
    else {
      const field=document.createElement("input");
      field.type="number";
      field.className="filter "+(buffer?"bufbytes":"scalparam");
      field.dataset.key=key;
      field.setAttribute("aria-label",key);
      if (buffer) field.min=a.minimum || 1;
      field.step=a.type.startsWith("f") ? "any" : "1";
      field.required=a.source==="default";
      field.placeholder=field.required ? "Required" : "Auto";
      field.value=field.required ? "" : buffer ? a.bytes : a.value;
      const describe=()=>{
        const source = field.validity.valueMissing ? "Required" :
          field.validity.rangeUnderflow ? "Minimum "+field.min :
          !field.validity.valid ? "Invalid number" :
          !field.value ? "Auto on prepare" : field.value===field.defaultValue ? a.source : "Edited";
        hint.textContent=[source,buffer && a.access.join("+")].filter(Boolean).join(" · ");
      };
      field.defaultValue=field.value;
      describe();
      field.oninput=()=>{
        const map=buffer ? state.bench.bufferBytes : state.bench.params;
        if (!field.value) delete map[key];
        else map[key]=field.valueAsNumber;
        describe();
        resetBench(false);
        showIssues(true);
      };
      row.append(field);
    }
    groups.get(a.kernel).append(row);
  }

  function showIssues(edited) {
    const status=$("benchStatus");
    const invalid=[...box.querySelectorAll("input:invalid")];
    const other=edited ? [] : res.issues.filter(issue=>!invalid.some(field=>
      issue.startsWith("Set "+field.dataset.key+" ") || issue.startsWith(field.dataset.key+" needs at least ")));
    status.classList.toggle("fail",!!(invalid.length || other.length));
    status.textContent=other.join("\n") || (invalid.length ? "" : edited ? "Prepare again to apply changes." : detail);
    for (const field of invalid) {
      const link=document.createElement("button");
      link.textContent=field.dataset.key+" · "+field.labels[0].querySelector("small").textContent;
      link.onclick=()=>focusBenchInput(field);
      status.append(link);
    }
    if (edited) updatePrepareButton();
  }
  showIssues(false);
}

async function benchRun() {
  const prepared=state.bench.prepared;
  if (!prepared || prepared.issues.length) return;
  const {suite,mode,digest}=prepared;
  const id=++benchRequest;
  $("btnPrepare").disabled=$("btnRun").disabled=true;
  $("benchStatus").textContent=mode==="capture" ? "Capturing reference outputs…" : "Checking outputs before timing…";
  try {
    const res = await postJSON("/api/bench/run", {suite,mode,digest,timing:mode!=="capture"});
    if (id!==benchRequest) return;
    state.bench.lastRun = res;
    renderBenchResults(res);
    refreshHistory();
    const ok=res.passed && (mode==="capture" || (res.benchReturncode===0 && res.timings?.length && res.timings.every(t=>t.state==="ok")));
    $("benchStatus").textContent=ok ? "Finished "+suite : "Run failed. See Results.";
    setStatus($("benchStatus").textContent,!ok);
  } catch(e) {
    if (id===benchRequest) $("benchStatus").textContent=e.message;
  } finally {
    if (id===benchRequest) $("btnPrepare").disabled=$("btnRun").disabled=false;
  }
}

function renderBenchResults(res) {
  const box = $("benchResults");
  let html = `<strong>${escapeHtml(res.suite)}</strong> · ${escapeHtml(res.mode)}<br>`;
  const ts = res.testSummary;
  if (ts) {
    const pass = res.passed ?? (res.testReturncode === 0 && ts.failedSampleCount===0 && ts.sampleCount>0);
    const total = (ts.trialCount || 0) + (ts.sampleCount || 0);
    const failed = (ts.failedSampleCount || 0) + (ts.failedTrialCount || 0);
    html += `<div>${res.mode === "capture" ? "Capture" : "Correctness"} <span class="${pass ? "pass" : "fail"}">
      ${pass ? "PASS" : "FAIL"} (${total - failed}/${total} ${ts.trialCount ? "checks" : "samples"})</span>
      <span class="muted small">${res.testSeconds}s</span></div>`;
    for (const issue of ts.planningIssues || [])
      html += '<p class="fail">'+escapeHtml(issue.message || issue.kind)+'</p>';
    for (const s of ts.samples || []) {
      const ex = s.expectations || {};
      html += `<div class="small">${escapeHtml(s.case)} —
        <span class="${s.passed ? "pass" : "fail"}">${s.passed ? "pass" : "FAIL"}</span>
        ${ex.expectation_count ? `· ${ex.passed_count}/${ex.expectation_count} expectations` : ""}</div>`;
    }
  } else if (res.testError) {
    html += `<pre class="fail small" style="white-space:pre-wrap">${escapeHtml(res.testError.slice(0, 1500))}</pre>`;
  }
  if (res.timings && res.timings.length) {
    for (const t of res.timings) {
      const prev = (res.previous && res.previous.timings || [])
        .find(p => p.name === t.name && p.configuration===t.configuration && p.trial===t.trial);
      let delta = "";
      if (prev && prev.meanMs && t.meanMs) {
        const d = (t.meanMs - prev.meanMs) / prev.meanMs * 100;
        delta = ` <span class="${d > 5 ? "fail" : d < -5 ? "pass" : "muted"}">${d >= 0 ? "+" : ""}${d.toFixed(1)}%</span>`;
      }
      const detail=t.trial==null ? "" : `<br>Config ${t.configuration} · Trial ${t.trial} · ${t.dispatches} dispatches`;
      html += `<table class="results"><caption>${escapeHtml(t.name)}${detail}</caption>
        <tr><th>Mean (ms)</th><th>p50 (ms)</th><th>Min (ms)</th><th>Iters</th></tr>
        <tr><td>${t.meanMs?.toFixed(3)}${delta}</td>
        <td>${t.p50Ms?.toFixed(3)}</td><td>${t.minMs?.toFixed(3)}</td>
        <td>${t.iterations}</td></tr></table>`;
    }
  } else if (res.benchError) {
    html += `<pre class="fail small" style="white-space:pre-wrap">${escapeHtml(res.benchError.slice(0, 1500))}</pre>`;
  }
  if (res.mode === "capture" && res.passed) {
    html += `<div class="muted small">goldens written to ${res.suite}/golden — switch mode to verify to compare</div>`;
  }
  box.innerHTML = html || '<div class="muted">no results</div>';
}

async function refreshHistory() {
  window.refreshSweeps?.();
  try {
    const data = await getJSON("/api/bench/goldens");
    const box = $("benchHistory");
    box.innerHTML = "";
    for (const s of data.suites) {
      const d = document.createElement("button");
      d.className = "item";
      d.innerHTML = `<span class="item-name">${escapeHtml(s.suite)}</span>
        <span class="count">${s.runCount} run${s.runCount===1?"":"s"} · ${s.goldens.length} golden${s.goldens.length===1?"":"s"}</span>`;
      d.title = s.runs.slice(-5).join("\n");
      d.addEventListener("click", async () => {
        $("suiteName").value = s.suite;
        resetBench();
        $("benchResults").textContent = s.runs.length ? "Loading results…" : "No runs yet.";
        const id = benchRequest;
        if (!s.runs.length) return;
        try {
          const result = await getJSON("/api/bench/result?"+new URLSearchParams({suite:s.suite,runId:s.runs.at(-1)}));
          if (id===benchRequest) renderBenchResults(result);
        } catch(e) {
          if (id===benchRequest) $("benchResults").textContent=e.message;
        }
      });
      box.appendChild(d);
    }
    if (!data.suites.length) box.innerHTML = '<div class="muted small">no suites yet</div>';
  } catch (e) { /* ignore */ }
}

/* ---------------- assistant ---------------- */
function currentSelection() {
  const ctx = {
    file: state.file,
    command: state.command || (state.view === "summary" && summaryPage === "program" ? preview?.name : "") || "",
    nodeIds: [...state.selected],
    kernel: state.kernel || "",
  };
  if (state.summary && state.view === "summary" && summaryPage === "source") {
    const line = srcView.selLine;
    ctx.command = state.summary.commands.find(c => line >= c.line && line <= c.endLine)?.name || "";
    ctx.sourceRange = [Math.max(1, line - 5), line + 15];
  } else if (state.inspected && state.inspected.line) {
    ctx.sourceRange = [Math.max(1, state.inspected.line - 5),
                       state.inspected.line + 15];
  }
  ctx.tokens = workspace.tokens;
  ctx.config = workspace.config;
  if (workspace.variant) {
    ctx.variant = workspace.variant.id;
    delete ctx.sourceRange;
  }
  if (state.view === "nodes" && state.inspected?.callee) {
    ctx.nodeIds = [state.inspected.id, ...ctx.nodeIds.filter(id => id !== state.inspected.id)];
    ctx.kernel = state.inspected.callee;
  }
  return ctx;
}

/* ---------------- UI binding ---------------- */
const narrow = matchMedia("(max-width: 1000px)");

function panel(side, visible) {
  if (narrow.matches && visible) panel(side === "Left" ? "Right" : "Left", false);
  const toggle = $("toggle" + side);
  toggle.setAttribute("aria-expanded", visible);
  $(toggle.getAttribute("aria-controls")).hidden = !visible;
  $("shade").hidden = !narrow.matches || ($("sidebar").hidden && $("rightPanel").hidden);
  $("focusMode").setAttribute("aria-pressed", $("sidebar").hidden && $("rightPanel").hidden);
}

function closeDrawers() {
  if (narrow.matches) {
    panel("Left", false);
    panel("Right", false);
  }
}

function activateTab(name) {
  for (const tab of document.querySelectorAll(".tab")) {
    const active = name === tab.dataset.tab;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-pressed", active);
    $("tab-" + tab.dataset.tab).classList.toggle("active", active);
  }
  if (name === "bench") refreshHistory();
  if (name === "assistant") assistantPanel.refresh();
}

function updateViewControls() {
  const summary = state.view === "summary";
  const families = summary && summaryPage === "families";
  const inKernel = state.view === "kernel";
  $("home").classList.toggle("active", summary);
  $("summaryTabs").hidden = !summary;
  $("viewTitle").hidden = summary;
  $("btnBack").hidden = summary && !fileTrail.length;
  $("btnBack").title = fileTrail.length ? "Back to " + fileTrail.at(-1).file.split("/").pop() : "Back";
  $("viewTitle").title = $("viewTitle").textContent;
  $("foldToggle").hidden = $("factorToggle").hidden = !inKernel;
  $("nodeFilter").hidden = state.view !== "nodes";
  $("notice").hidden = !summary || summaryPage !== "program" || !$("notice").textContent;
  $("summaryOverlay").hidden = !families;
  const source = (summary && summaryPage === "source") ||
    (state.view === "clusters" && !state.graph.clusters.length);
  $("sourcePage").hidden = !source;
  $("canvasTools").hidden = families || source;
  if ($("srcBox")) {
    const parent = source ? $("sourcePage") : $("tab-inspector");
    if ($("srcBox").parentElement !== parent) parent.appendChild($("srcBox"));
  }
  for (const id of ["kernelCrumb", "kernelClosure"]) {
    if ($(id)) $(id).hidden = !inKernel;
  }
  if (!inKernel) state.kernel = state.kernelGraph = null;
  for (const b of document.querySelectorAll("#sidebar .item")) {
    const name = inKernel ? state.kernel : state.command;
    b.classList.toggle("active", b.dataset.name === name);
  }
  if (!summary && !inKernel && !state.inspected) inspectCommand(preview, false);
  markInspected();
  workspace.sync();
}

function bindUI() {
  const resize = () => {
    panel("Left", !narrow.matches && innerWidth >= 1180);
    panel("Right", !narrow.matches);
    $("focusMode").hidden = narrow.matches;
  };
  resize();
  narrow.addEventListener("change", resize);
  matchMedia("(min-width: 1180px)").addEventListener("change", resize);
  new ResizeObserver(() => {
    if (state.summary && state.view === "summary" && summaryPage === "program") drawOverview();
    else if (state.view === "nodes" || state.view === "kernel") {
      const node = $("graph").querySelector(".inspected");
      if (node) view.reveal(node);
    } else view.fit();
  }).observe($("graph"));
  $("shade").onclick = closeDrawers;
  $("focusMode").onclick = () => {
    const show = $("sidebar").hidden && $("rightPanel").hidden;
    panel("Left", show);
    panel("Right", show);
  };
  for (const side of ["Left", "Right"]) {
    const button = $("toggle" + side);
    button.onclick = () => panel(side, button.getAttribute("aria-expanded") !== "true");
  }
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !$("modal").open) closeDrawers();
  });
  document.querySelectorAll(".section-title").forEach(button => {
    button.onclick = () => {
      const target = $(button.getAttribute("aria-controls"));
      target.hidden = !target.hidden;
      button.setAttribute("aria-expanded", !target.hidden);
    };
  });
  $("home").onclick = () => {
    closeDrawers();
    renderSummaryView(defaultPage());
  };
  $("programTab").onclick = () => renderSummaryView("program");
  $("sourceTab").onclick = () => renderSummaryView("source");
  $("familyTab").onclick = () => renderSummaryView("families");
  $("zoomIn").onclick = () => view.zoom(1.25);
  $("zoomOut").onclick = () => view.zoom(0.8);
  $("zoomValue").onclick = () => view.zoom(1 / view.scale);
  $("ask").onclick = () => {
    panel("Right", true);
    activateTab("assistant");
    $("chatInput").focus();
  };
  $("packageSelect").addEventListener("change", (e) => loadPackage(e.target.value));
  $("fileSelect").addEventListener("change", (e) => loadFile(e.target.value));
  $("kernelFilter").addEventListener("input", renderKernelList);
  $("btnBack").addEventListener("click", () => {
    if (workspace.back()) return;
    if (fileTrail.length && !state.kernelStack.length && (
      state.view==="summary" || state.view==="clusters" || (state.view==="kernel" && !state.graph))) {
      return backToCaller();
    }
    if (state.view === "kernel") {
      if (state.kernelStack.length) {
        // return to the caller up the func.call chain
        const prev = state.kernelStack.pop();
        openKernel(prev, "back",state.variantStack.pop());
      } else {
        if (kernelParent === "nodes") expandCluster(state.cluster, state.clusterFromGroup);
        else if (kernelParent === "layerGroup") renderLayerGroup();
        else if (state.graph) renderClusters();
        else renderSummaryView();
        if (parentPosition) view.restorePosition(parentPosition);
      }
    } else if (state.view === "nodes") {
      if (state.clusterFromGroup && state.layerGroup) renderLayerGroup();
      else renderClusters();
    } else if (state.view === "layerGroup") {
      renderClusters();
    } else if (state.view === "clusters") {
      renderSummaryView();
    }
  });
  $("btnFit").addEventListener("click", () => view.fit(true));
  $("foldTrivial").addEventListener("change", () => {
    if (state.view === "kernel") renderKernelView();
  });
  $("factorRuns").addEventListener("change", () => {
    if (state.view === "kernel") renderKernelView();
  });
  $("nodeFilter").addEventListener("input", () => {
    if (state.view === "nodes") renderNodes(true);
  });
  document.querySelectorAll(".tab").forEach(t => {
    t.onclick = () => activateTab(t.dataset.tab);
  });
  $("btnClearSel").addEventListener("click", () => {
    state.selected.clear();
    renderBenchSelection();
  });
  $("btnPrepare").addEventListener("click", benchPrepare);
  $("btnRun").addEventListener("click", benchRun);
  $("benchMode").onchange=renderBenchSelection;
  $("authoredCase").onchange=()=>resetBench();
  $("suiteName").oninput=()=>{
    resetBench();
    $("benchResults").textContent="Choose a suite in History to view a saved run.";
  };
  $("viewModule").onclick=()=>{
    const r=state.bench.prepared;
    if (r) showModal(r.suite+" · "+r.digest,r.moduleSource);
  };

}

init();

/* Headless helpers: #smoke runs the full smoke test; #view-clusters /
   #view-nodes / #view-kernel drive to a view and stop (screenshots);
   #view-bench drives the full bench flow through the UI. */
if (/^#view-gdn[0-3]?$/.test(location.hash)) {
  const STOP = (location.hash.match(/(\d)$/) || [null, "3"])[1] | 0;
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    const shot = (name) => {
      // signal for external screenshot: set title
      document.title = "SHOT-" + name;
    };
    const finish = () => {
      const div = document.createElement("div");
      div.id = "smokeResult";
      div.textContent = out.join(" | ");
      document.body.appendChild(div);
      document.title = "VIEW-DONE";
    };
    await new Promise(r => setTimeout(r, 1500));
    try {
      await openKernel("g_gdn_conv");
      await new Promise(r => setTimeout(r, 800));
      const count = () => ({
        ops: document.querySelectorAll("#graph .kernel-op").length,
        boxes: document.querySelectorAll("#graph .kcontainer").length,
        crumb: (document.getElementById("kernelCrumb")?.textContent || "")
          .slice(0, 100),
      });
      let c = count();
      log(`L0: ${c.ops} ops, ${c.boxes} boxes | crumb: ${c.crumb}`);
      const richBoxes = document.querySelectorAll("#graph .kcontainer.if.rich");
      const secLabels = [...document.querySelectorAll("#graph .if-sec-label")]
        .map(t => t.textContent).join(", ");
      log(`rich if boxes: ${richBoxes.length} | sections: ${secLabels}`);
      if (STOP === 0) { finish(); return; }

      // find and click the structural "if …" group box (not launch-config)
      const boxByLabel = (re) =>
        [...document.querySelectorAll("#graph .kcontainer")].find(b => {
          const l = b.parentElement.querySelector(".kcontainer-label");
          return l && re.test(l.textContent || "");
        });
      const liveBox = boxByLabel(/^if\s.*live/) ||
        [...document.querySelectorAll("#graph .kcontainer")].pop();
      if (liveBox) {
        liveBox.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await new Promise(r => setTimeout(r, 800));
        c = count();
        log(`L1: ${c.ops} ops, ${c.boxes} boxes | crumb: ${c.crumb}`);
      }
      if (STOP === 1) { finish(); return; }
      // inside the if group: branches render directly under section
      // bands (no click-through boxes); log the bands, then click the
      // for-loop container inside the then band
      const bands = document.querySelectorAll("#graph .if-band").length;
      const forBox = boxByLabel(/^for\s/) ||
        document.querySelector("#graph .kcontainer");
      if (forBox) {
        forBox.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await new Promise(r => setTimeout(r, 800));
        c = count();
        log(`L2: ${c.ops} ops, ${c.boxes} boxes, bands: ${bands} | crumb: ${c.crumb}`);
      }
      if (STOP === 2) { finish(); return; }
      // one more level inside the for loop
      const box3 = document.querySelector("#graph .kcontainer");
      if (box3) {
        box3.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await new Promise(r => setTimeout(r, 800));
        c = count();
        log(`L3: ${c.ops} ops, ${c.boxes} boxes | crumb: ${c.crumb}`);
      }
      log("title: " + $("viewTitle").textContent.slice(0, 130));
    } catch (e) { log("GDN ERROR: " + e.message); }
    const div = document.createElement("div");
    div.id = "smokeResult";
    div.textContent = out.join(" | ");
    document.body.appendChild(div);
    document.title = "VIEW-DONE";
  })();
}

if (location.hash === "#view-bench") {
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    await new Promise(r => setTimeout(r, 1500));
    try {
      // open a small command program and select its first launch
      const cmd = state.summary.commands.find(c => c.name === "llm_dflash_warm")
        || state.summary.commands[0];
      await openCommand(cmd.name);
      const firstLaunch = state.graph.nodes.find(n => n.kind === "launch");
      state.selected.add(firstLaunch.id);
      renderBenchSelection();
      log("selected: " + firstLaunch.label + " id=" + firstLaunch.id +
        " stmtIndex=" + firstLaunch.stmtIndex +
        " cmd=" + state.command);

      // switch to bench tab
      document.querySelector('.tab[data-tab="bench"]').click();
      $("suiteName").value = "uitest";
      $("benchMode").value = "capture";
      await benchPrepare();
      log("prepared: " + (state.bench.prepared ?
        state.bench.prepared.cases.length + " cases" : "FAILED")
        + " status=" + $("status").textContent.slice(0, 300));
      log("argInputs: " + document.querySelectorAll("#benchArgs input").length);

      await benchRun();
      const r1 = state.bench.lastRun;
      log("capture rc=" + (r1 ? r1.testReturncode : "?"));

      $("benchMode").value = "verify";
      await benchPrepare();
      await benchRun();
      const r2 = state.bench.lastRun;
      log("verify rc=" + (r2 ? r2.testReturncode : "?") +
        " timings=" + (r2 && r2.timings ? r2.timings.length : 0) +
        " meanMs=" + (r2 && r2.timings && r2.timings[0] ?
          r2.timings[0].meanMs?.toFixed(3) : "?"));
      log("resultsHtml: " + $("benchResults").textContent.slice(0, 120));
    } catch (e) {
      log("BENCH ERROR: " + e.message);
    }
    const div = document.createElement("div");
    div.id = "smokeResult";
    div.textContent = out.join(" | ");
    document.body.appendChild(div);
    document.title = "VIEW-DONE";
  })();
}

/* Headless driver: #view-layers[N] — cluster grid with identical-layer
   grouping. N=0: grid only; N=1: + biggest group's member grid;
   N=2: + first member's node view; N=3: + back-navigation check.
   Reports into #smokeResult. */
/* Headless driver: #view-expr — inlined arithmetic expressions.
   Opens a kernel rich in arithmetic, counts expression boxes, clicks one
   and reports the inspector's expression text. */
if (location.hash === "#view-expr") {
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    const finish = () => {
      const div = document.createElement("div");
      div.id = "smokeResult";
      div.textContent = out.join(" | ");
      document.body.appendChild(div);
      document.title = "VIEW-DONE";
    };
    await new Promise(r => setTimeout(r, 1500));
    try {
      await openKernel("g_head_mv_t16_q8");
      await new Promise(r => setTimeout(r, 800));
      const ops = document.querySelectorAll("#graph .kernel-op").length;
      const exprs = [...document.querySelectorAll("#graph .kernel-op.expr")];
      const inls = [...document.querySelectorAll("#graph .kernel-op.inline")];
      const sub = inls.find(b => (b.parentElement.textContent || "").includes("["));
      const sample = sub
        ? (sub.parentElement.textContent || "").replace(/\s+/g, " ").trim().slice(0, 60)
        : "";
      log(`boxes: ${ops} ops, ${exprs.length} expressions | ` +
        $("viewTitle").textContent.slice(0, 80));
      log(`inline: ${inls.length} boxes, sample: ${sample}`);
      const opTextOf = (b) => {
        const g = b.parentElement;
        const t = g && g.querySelector(".kt-op");
        return t ? t.textContent : "";
      };
      const cmps = inls.filter(b =>
        /!=|==|<=|>=|\s<\s|\s>\s/.test(opTextOf(b)));
      log(`cmp inline: ${cmps.length}` +
        (cmps.length ? `, e.g. ${opTextOf(cmps[0]).slice(0, 40)}` : ""));
      if (!exprs.length) { log("EXPR ERROR: no expression boxes"); finish(); return; }
      // click the widest expression (most merged chain)
      const biggest = exprs.map(b => {
        const t = b.parentElement.textContent || "";
        return { b, n: t.length };
      }).sort((a, b) => b.n - a.n)[0];
      biggest.b.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise(r => setTimeout(r, 500));
      const insp = $("inspector").textContent || "";
      const m = insp.match(/expression\s*([^|]+?)\s*chain|expression\s*(\S.*?)\s*op\s/s);
      log("inspector: " + insp.replace(/\s+/g, " ").slice(0, 220));
    } catch (e) { log("EXPR ERROR: " + e.message); }
    finish();
  })();
}

/* Headless driver: #view-func — func.call click-through to function
   definitions. Scenario A: kernel -> func via the inspector button.
   Scenario B: func -> func -> func via double-click, then back
   navigation (btnBack + breadcrumb segment jump). */
if (location.hash === "#view-func") {
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    const finish = () => {
      const div = document.createElement("div");
      div.id = "smokeResult";
      div.textContent = out.join(" | ");
      document.body.appendChild(div);
      document.title = "VIEW-DONE";
    };
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const title = () => ($("viewTitle").textContent || "").slice(0, 60);
    const crumb = () => (document.getElementById("kernelCrumb")?.textContent || "")
      .replace(/\s*›\s*/g, ">").slice(0, 90);
    // find the op box <g> whose operation text starts with @callee
    const callBox = (callee) => [...document.querySelectorAll("#graph g")]
      .find(g => {
        const t = g.querySelector(".kt-op");
        return t && t.textContent.startsWith("@" + callee);
      });
    try {
      await wait(1500);
      /* scenario A: kernel -> func through the inspector button */
      await openKernel("g_gdn_conv_commit");
      await wait(800);
      log(`A0: ${title()} | stack=${state.kernelStack.length}`);
      const boxA = callBox("g_gdn_span");
      if (!boxA) { log("FUNC ERROR: no @g_gdn_span box at kernel root"); finish(); return; }
      boxA.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await wait(400);
      const hasBtn = !!$("btnOpenFunc");
      log(`A1: inspector button=${hasBtn}`);
      if (!hasBtn) { log("FUNC ERROR: no open-function button"); finish(); return; }
      $("btnOpenFunc").click();
      await wait(900);
      const boxesA = document.querySelectorAll("#graph .kernel-op").length;
      log(`A2: ${title()} | boxes=${boxesA} | crumb: ${crumb()} | stack=${state.kernelStack.length}`);
      /* scenario B: func -> func -> func via double-click */
      await openKernel("g_q4_k_icodes");   // fresh entry: resets stack
      await wait(800);
      log(`B0: ${title()} | stack=${state.kernelStack.length}`);
      const boxB1 = callBox("g_k_metadata");
      if (!boxB1) { log("FUNC ERROR: no @g_k_metadata box"); finish(); return; }
      boxB1.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
      await wait(900);
      log(`B1: ${title()} | crumb: ${crumb()} | stack=${state.kernelStack.length}`);
      const boxB2 = callBox("g_k_scale_minimum");
      if (!boxB2) { log("FUNC ERROR: no @g_k_scale_minimum box"); finish(); return; }
      boxB2.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
      await wait(900);
      log(`B2: ${title()} | crumb: ${crumb()} | stack=${state.kernelStack.length}`);
      /* back down the chain */
      $("btnBack").click();
      await wait(900);
      log(`B3 back1: ${title()} | stack=${state.kernelStack.length}`);
      $("btnBack").click();
      await wait(900);
      log(`B4 back2: ${title()} | stack=${state.kernelStack.length}`);
      /* drill again, then jump to the root via the breadcrumb segment */
      const boxB3 = callBox("g_k_metadata");
      boxB3.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
      await wait(900);
      const boxB4 = callBox("g_k_scale_minimum");
      boxB4.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
      await wait(900);
      log(`B5: ${title()} | stack=${state.kernelStack.length}`);
      const seg0 = document.querySelector("#kernelCrumb .crumb-seg");
      seg0.click();
      await wait(900);
      log(`B6 crumbJump: ${title()} | crumb: ${crumb()} | stack=${state.kernelStack.length}`);
    } catch (e) { log("FUNC ERROR: " + e.message); }
    finish();
  })();
}

/* Headless driver: #view-ifbox — if-then-else one-box display.
   Checks the rich parent-view if box (condition + then/else sections)
   and the if-group view's then/else section bands. */
if (location.hash === "#view-ifbox") {
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    const finish = () => {
      const div = document.createElement("div");
      div.id = "smokeResult";
      div.textContent = out.join(" | ");
      document.body.appendChild(div);
      document.title = "VIEW-DONE";
    };
    const clickText = async (txt) => {
      const box = [...document.querySelectorAll("#graph .kcontainer")]
        .find(b => (b.parentElement.textContent || "").includes(txt));
      if (box) box.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise(r => setTimeout(r, 700));
      return !!box;
    };
    await new Promise(r => setTimeout(r, 1500));
    try {
      await openKernel("g_head_select");
      await new Promise(r => setTimeout(r, 800));
      const rich = document.querySelectorAll("#graph .kcontainer.if.rich").length;
      const secs = [...document.querySelectorAll("#graph .if-sec-label")]
        .map(t => t.textContent).join(", ");
      log(`rich: ${rich} boxes, sections: ${secs}`);
      // drill into the if-then-else group (path skips then/else levels:
      // branch contents render directly in the group view)
      await clickText("if live_span");
      await clickText("if selected");
      await clickText("if greedy");
      const bands = [...document.querySelectorAll("#graph .if-band")];
      const labels = [...document.querySelectorAll("#graph .if-band-label")]
        .map(t => t.textContent).join(",");
      log(`bands: ${bands.length} (${labels}) | crumb: ` +
        (document.getElementById("kernelCrumb")?.textContent || "").slice(0, 90));
    } catch (e) { log("IFBOX ERROR: " + e.message); }
    finish();
  })();
}

if (/^#view-layers[0-3]?$/.test(location.hash)) {
  const STOP = (location.hash.match(/(\d)$/) || [null, "2"])[1] | 0;
  (async () => {
    const out = [];
    const log = (m) => out.push(m);
    const finish = () => {
      const div = document.createElement("div");
      div.id = "smokeResult";
      div.textContent = out.join(" | ");
      document.body.appendChild(div);
      document.title = "VIEW-DONE";
    };
    await new Promise(r => setTimeout(r, 1500));
    try {
      const adv = state.summary.commands.find(c => c.name === "llm_advance");
      await openCommand((adv || state.summary.commands[0]).name);
      await new Promise(r => setTimeout(r, 800));
      const boxes = document.querySelectorAll("#graph .cluster-box").length;
      const grpBoxes = [...document.querySelectorAll(
        "#graph .cluster-box.layer-group")];
      log(`grid: ${boxes} boxes, ${grpBoxes.length} layer groups | ` +
        $("viewTitle").textContent);
      if (STOP === 0 || !grpBoxes.length) { finish(); return; }
      // biggest group by member count (parsed from the ×N label)
      const biggest = grpBoxes.map(b => {
        const t = b.parentElement.textContent || "";
        const m = t.match(/×(\d+)/);
        return { b, n: m ? +m[1] : 0 };
      }).sort((a, b) => b.n - a.n)[0];
      biggest.b.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise(r => setTimeout(r, 800));
      const members = document.querySelectorAll("#graph .cluster-box").length;
      log(`group ×${biggest.n}: ${members} member boxes | ` +
        $("viewTitle").textContent);
      if (STOP === 1) { finish(); return; }
      const first = document.querySelector("#graph .cluster-box");
      first.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise(r => setTimeout(r, 800));
      const nodeBoxes = document.querySelectorAll("#graph .node-box").length;
      log(`member: ${nodeBoxes} node boxes | ${$("viewTitle").textContent}`);
      if (STOP === 2) { finish(); return; }
      // back-navigation: nodes -> member grid -> cluster grid
      $("btnBack").click();
      await new Promise(r => setTimeout(r, 500));
      log(`back1: ${$("viewTitle").textContent}`);
      $("btnBack").click();
      await new Promise(r => setTimeout(r, 500));
      log(`back2: ${$("viewTitle").textContent}`);
    } catch (e) { log("LAYERS ERROR: " + e.message); }
    finish();
  })();
}

if (location.hash.startsWith("#view-") &&
    location.hash !== "#view-bench" && location.hash !== "#view-expr" &&
    location.hash !== "#view-ifbox" && location.hash !== "#view-func" &&
    !/^#view-gdn[0-3]?$/.test(location.hash) &&
    !/^#view-layers[0-3]?$/.test(location.hash)) {
  (async () => {
    await new Promise(r => setTimeout(r, 1500));
    try {
      const cmd = state.summary.commands.slice()
        .sort((a, b) => b.launchCount - a.launchCount)[0];
      // prefer llm_advance for layer-cluster screenshots
      const adv = state.summary.commands.find(c => c.name === "llm_advance");
      await openCommand((adv || cmd).name);
      if (location.hash === "#view-nodes") {
        const big = state.graph.clusters.slice()
          .sort((a, b) => b.launchCount - a.launchCount)[0];
        expandCluster(big.id);
        const firstLaunch = state.graph.nodes.find(n =>
          n.kind === "launch" && big.nodeIds.includes(n.id));
        if (firstLaunch) { state.selected.add(firstLaunch.id); inspectNode(firstLaunch); }
        renderNodes(true); renderBenchSelection();
      } else if (location.hash.startsWith("#view-kernel")) {
        // #view-kernel | #view-kernel=<name> | #view-kernel=<name>~<box>~<box>
        // (each ~ part clicks the first container box containing that text)
        const spec = location.hash.slice("#view-kernel".length)
          .replace(/^=/, "");
        const parts = spec.split("~");
        const name = parts[0] ||
          state.summary.kernelFamilies[0].kernels[0];
        await openKernel(decodeURIComponent(name));
        for (const part of parts.slice(1)) {
          await new Promise(r => setTimeout(r, 600));
          const want = decodeURIComponent(part);
          if (want.startsWith("@")) {
            // @node — click the first op box (exercises the inspector);
            // @expr — click the first inlined-expression box
            const sel = want === "@expr"
              ? "#graph .kernel-op.expr" : "#graph .kernel-op";
            const rect = document.querySelector(sel) ||
              document.querySelector("#graph .kernel-op");
            if (rect) {
              rect.dispatchEvent(new MouseEvent("click", { bubbles: true }));
              await new Promise(r => setTimeout(r, 400));
            }
            continue;
          }
          // .kcontainer is the <rect>; the label text lives in the <g>
          const box = [...document.querySelectorAll("#graph .kcontainer")]
            .find(b => (b.parentElement.textContent || "").includes(want));
          if (box) {
            box.dispatchEvent(new MouseEvent("click", { bubbles: true }));
            await new Promise(r => setTimeout(r, 600));
          }
        }
      }
    } catch (e) { setStatus("view error: " + e.message, true); }
    document.title = "VIEW-DONE";
  })();
}

/* Headless smoke test: open page with #smoke to drive the main flows
   and report into #smokeResult (used by tests/smoke.sh). */
if (location.hash === "#smoke") {
  (async () => {
    const out = [];
    const log = (m) => { out.push(m); };
    try {
      await new Promise(r => setTimeout(r, 1500));  // let init finish
      log("init: " + $("status").textContent);
      if (!state.summary) throw new Error("no summary loaded");
      log("summary: " + state.summary.kernelCount + " kernels");
      const map = document.querySelectorAll(".map-card.command");
      if (map.length < state.summary.commandCount || !$("openGraph"))
        throw new Error("missing program graph or inspector");
      $("familyTab").click();
      if ($("families").children.length !== state.summary.kernelFamilies.length)
        throw new Error("incomplete family list");
      $("programTab").click();

      // open the largest command program
      const cmd = state.summary.commands.slice()
        .sort((a, b) => b.launchCount - a.launchCount)[0];
      await openCommand(cmd.name);
      log("graph: " + (state.graph ? state.graph.stats.launchCount + " launches, " +
        state.graph.clusters.length + " clusters" : "FAILED"));

      // expand the biggest cluster
      if (state.graph && state.graph.clusters.length) {
        const big = state.graph.clusters.slice()
          .sort((a, b) => b.launchCount - a.launchCount)[0];
        expandCluster(big.id);
        const boxes = document.querySelectorAll("#graph .node-box").length;
        const edges = document.querySelectorAll("#graph .edge").length;
        log("cluster " + big.id + ": " + boxes + " nodes, " + edges + " edges rendered");
        // select first launch node for bench
        const firstLaunch = state.graph.nodes.find(n =>
          n.kind === "launch" && big.nodeIds.includes(n.id));
        if (firstLaunch) {
          state.selected.add(firstLaunch.id);
          renderBenchSelection();
          log("selection: " + state.selected.size);
        }
      }

      // open a kernel
      const kname = state.summary.kernelFamilies[0].kernels[0];
      await openKernel(kname);
      const kop = document.querySelectorAll("#graph .kernel-op").length;
      log("kernel " + kname + ": " + kop + " ops rendered");

      // Check context assembly without sending anything to a connected client.
      const ctx = await postJSON("/api/assistant/context",currentSelection());
      log("assistant context: " + ctx.kernel?.name);

      // layout debug
      const ki = document.querySelector("#kernelList .item");
      if (ki) {
        const r = ki.getBoundingClientRect();
        const lr = $("kernelList").getBoundingClientRect();
        log(`kernelItem rect: ${Math.round(r.width)}x${Math.round(r.height)} ` +
            `list: ${Math.round(lr.width)}x${Math.round(lr.height)} ` +
            `items: ${document.querySelectorAll("#kernelList .item").length}`);
      }
    } catch (e) {
      log("SMOKE ERROR: " + e.message);
    }
    const div = document.createElement("div");
    div.id = "smokeResult";
    div.textContent = out.join(" | ");
    document.body.appendChild(div);
    document.title = "SMOKE-DONE";
  })();
}
