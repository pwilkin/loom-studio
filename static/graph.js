/* loom-studio graph renderer — SVG with pan/zoom.
   Views: cluster grid, command-graph nodes, kernel SSA dataflow. */
"use strict";

const SVGNS = "http://www.w3.org/2000/svg";

const NODE_W = 176, NODE_H = 36, COL_GAP = 70, ROW_GAP = 16;
const CLUSTER_W = 210, CLUSTER_H = 92, CLUSTER_GAP = 18;

function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

function truncate(s, n) {
  s = String(s ?? "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

class GraphView {
  constructor(svg) {
    this.svg = svg;
    // background rect lives in screen space (outside the viewport) so it
    // never pollutes getBBox() used by fit()
    this.bg = el("rect", { x: 0, y: 0, width: "100%", height: "100%",
      fill: "transparent", class: "bg" }, svg);
    this.viewport = el("g", {}, svg);
    this.scale = 1; this.tx = 0; this.ty = 0;
    this._bindPanZoom();
  }

  _apply() {
    document.getElementById("zoomValue").textContent = Math.round(this.scale * 100) + "%";
    this.viewport.setAttribute("transform",
      `translate(${this.tx},${this.ty}) scale(${this.scale})`);
  }

  getPosition() {
    return { scale: this.scale, tx: this.tx, ty: this.ty };
  }

  restorePosition({ scale, tx, ty }) {
    this.scale = scale;
    this.tx = tx;
    this.ty = ty;
    this._apply();
  }

  reveal(node) {
    const rect = this.svg.getBoundingClientRect();
    const box = node.getBoundingClientRect();
    if (box.right > rect.right || box.left < rect.left) {
      this.tx += rect.left + rect.width / 2 - box.left - box.width / 2;
      this._apply();
    }
  }

  zoom(factor, x = this.svg.clientWidth / 2, y = this.svg.clientHeight / 2) {
    const next = Math.min(4, Math.max(Math.min(this.scale, 0.08), this.scale * factor));
    this.tx = x - (x - this.tx) * (next / this.scale);
    this.ty = y - (y - this.ty) * (next / this.scale);
    this.scale = next;
    this._apply();
  }

  _bindPanZoom() {
    let drag;
    this.svg.addEventListener("pointerdown", e => {
      if (e.button !== 0 || !e.isPrimary) return;
      drag = { x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty };
    });
    this.svg.addEventListener("pointermove", e => {
      if (!drag || !e.isPrimary) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!this.svg.hasPointerCapture(e.pointerId)) {
        if (Math.hypot(dx, dy) < 5) return;
        this.svg.setPointerCapture(e.pointerId);
      }
      this.tx = drag.tx + dx;
      this.ty = drag.ty + dy;
      this._apply();
    });
    this.svg.addEventListener("pointercancel", () => { drag = null; });
    window.addEventListener("pointerup", () => { drag = null; });
    this.svg.addEventListener("wheel", e => {
      e.preventDefault();
      const rect = this.svg.getBoundingClientRect();
      this.zoom(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - rect.left, e.clientY - rect.top);
    }, { passive: false });
  }

  clear() {
    while (this.viewport.firstChild) this.viewport.removeChild(this.viewport.firstChild);
  }

  fit(all = false) {
    const padding = this.svg.clientWidth > 600 ? 24 : 12;
    const topInset = ["kernelCrumb", "kernelClosure", "notice"]
      .reduce((sum, id) => sum + (document.getElementById(id)?.offsetHeight || 0), 0);

    const bbox = this.viewport.getBBox();
    if (!bbox.width || !bbox.height) return;
    const rect = this.svg.getBoundingClientRect();
    const availH = Math.max(1, rect.height - padding * 2 - topInset - 52);
    const s = Math.min(Math.max(1, rect.width - padding * 2) / bbox.width,
                       availH / bbox.height, 1.5);
    // Start large data-flow graphs at a readable scale. Fit still shows the whole graph.
    const detailed = this.viewport.querySelector(".node-box, .kernel-op, .kcontainer");
    const minimum = detailed ? 0.95 : this.viewport.querySelector(".map-card") ? 0.78 : 0.7;
    this.scale = all ? s : Math.max(minimum, s);
    this.tx = padding - bbox.x * this.scale +
      Math.max(0, rect.width - padding * 2 - bbox.width * this.scale) / 2;
    this.ty = padding + topInset - bbox.y * this.scale +
      Math.max(0, availH - bbox.height * this.scale) / 2;
    this._apply();
  }

  // Each wire here represents membership or a call, not buffer flow.
  renderOverview(summary, current, onSelect, onOpen, keepPosition) {
    this.clear();
    const wires = el("g", { class: "wires" }, this.viewport);
    const cards = el("g", {}, this.viewport);
    const commands = summary.commands;
    const callees = current.topCallees.slice(0, 6);
    const compact = this.svg.clientWidth < 610;
    const pitch = compact ? 76 : 84, height = 66;
    const center = (commands.length - 1) * pitch / 2;
    const selectedY = commands.indexOf(current) * pitch;
    const fileW = compact ? 292 : 158, commandX = compact ? 38 : 230;
    const commandW = compact ? 254 : 226, calleeX = 542;
    const rightCenter = Math.min(Math.max(selectedY, 2 * pitch), center * 2 - 2 * pitch);
    const targetY = commands.length < 6 ? center : rightCenter;
    const line = (x, y, x2, y2, kind) => {
      const mid = (x + x2) / 2;
      el("path", { class: kind,
        d: `M${x},${y} C${mid},${y} ${mid},${y2} ${x2},${y2}` }, wires);
    };
    const port = (x, y, kind) =>
      el("circle", { cx: x, cy: y, r: 4, class: "port " + kind }, this.viewport);
    const label = (parent, x, y, cls, text) => {
      el("text", { x, y, class: cls }, parent).textContent = text;
    };
    const card = (x, y, w, h, kind, title, action) => {
      const group = el("g", { class: "map-card " + kind,
        transform: `translate(${x},${y - h / 2})` }, cards);
      el("title", {}, group).textContent = title;
      el("rect", { width: w, height: h, rx: 10, class: "surface" }, group);
      if (action) {
        group.setAttribute("role", "button");
        group.setAttribute("aria-label", title);
        group.setAttribute("tabindex", 0);
        group.addEventListener("click", action);
        group.addEventListener("keydown", e => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            action(e);
          }
        });
      }
      return group;
    };
    const icon = (parent, name, x, y, size = 18) =>
      el("use", { href: "#" + name, x, y, width: size, height: size, class: "icon" }, parent);
    const filename = summary.path.split("/").pop();
    if (compact) {
      const file = card(0, -pitch - 8, fileW, 64, "file", filename);
      icon(file, "file", 15, 14);
      label(file, 42, 27, "map-name", truncate(filename, 23));
      label(file, 42, 48, "map-meta", `${summary.commandCount} commands · ${summary.kernelCount} kernels`);
      port(16, -pitch + 24, "file");
    } else {
      const file = card(0, center, fileW, 124, "file", filename);
      icon(file, "file", 15, 16, 20);
      label(file, 43, 31, "map-type", "LOOM FILE");
      label(file, 16, 61, "map-name", truncate(filename, 14));
      label(file, 16, 86, "map-meta", summary.commandCount + " commands");
      label(file, 16, 105, "map-meta", summary.kernelCount + " kernels");
      port(fileW, center, "file");
    }

    commands.forEach((c, i) => {
      const y = i * pitch, selected = c === current;
      if (compact) {
        el("path", { d: `M16,${-pitch + 24} V${y - 10} q0 10 10 10 H${commandX}` }, wires);
      } else {
        line(fileW, center, commandX, y, selected ? "active" : "");
      }
      port(commandX, y, "command");
      const g = card(commandX, y, commandW, height,
        "command" + (selected ? " active" : ""), c.name,
        e => {
          if (e.key === "Enter" || (!compact && selected)) onOpen(c.name);
          else onSelect(c, compact);
        });
      icon(g, "command", 14, 14);
      label(g, 40, 28, "map-name", truncate(c.name, 21));
      label(g, 16, 49, "map-meta",
        `${c.launchCount.toLocaleString("en-US")} launches  ·  ${c.distinctCallees} callees`);
      if (compact) icon(g, "next", commandW - 28, 24);
      else if (selected && callees.length) port(commandX + commandW, y, "command");
    });
    if (!compact) {
      const firstY = targetY - (callees.length - 1) * 34;
      label(cards, calleeX, firstY - 43, "map-type",
        callees.length ? `TOP CALLEES   ·   ${callees.length} OF ${current.distinctCallees}` : "NO LAUNCHES");
      const commandNames = new Set(commands.map(c => c.name));
      const kernels = new Set(summary.kernelFamilies.flatMap(f => f.kernels));
      callees.forEach(([name, count], i) => {
        const y = firstY + i * 68;
        const isCmd = commandNames.has(name) || !!summary.links?.["command:"+name];
        const kind = isCmd ? "command" : "kernel";
        const available = isCmd || kernels.has(name) || !!summary.links?.["kernel:"+name];
        line(commandX + commandW, selectedY, calleeX, y, "callee");
        port(calleeX, y, kind);
        const g = card(calleeX, y, 254, 50, kind,
          name + " · " + count + " launches" + (available ? "" : " (external)"),
          available ? e => onOpen(name, !isCmd, e) : null);
        icon(g, kind, 14, 16);
        label(g, 40, 30, "callee-name", truncate(name, 22));
        label(g, 241, 30, "map-count", "×" + count);
      });
    }
    if (!keepPosition) {
      this.fit();
      // A manifest entry can be the last command in a long list.
      const bottom = this.ty + (selectedY + height / 2) * this.scale;
      const limit = this.svg.clientHeight - 80;
      if (bottom > limit) {
        this.ty -= bottom - limit;
        this._apply();
      }
    }
  }

  /* ---------------- cluster grid view ---------------- */
  /* Identical-layer grouping: clusters (layers) whose launch sequence —
     callee + grid shape per node, in source order — is identical are the
     same layer type and collapse into one group box. Returns render units
     in source order: {kind:"group", members:[cluster], type, noun} for
     groups of >=2, {kind:"cluster", cluster} for singletons. */
  layerGroupUnits(graph) {
    const nodes = {};
    (graph.nodes || []).forEach(n => { nodes[n.id] = n; });
    const bySig = new Map();
    const units = [];
    (graph.clusters || []).forEach(c => {
      const sig = c.nodeIds.map(id => {
        const n = nodes[id] || {};
        return (n.callee || "?") + "|" + JSON.stringify(n.gridDesc || null);
      }).join(";");
      let u = bySig.get(sig);
      if (!u) {
        u = { kind: "group", key: "lg" + bySig.size, members: [] };
        bySig.set(sig, u);
        units.push(u);
      }
      u.members.push(c);
    });
    return units.map(u => {
      if (u.members.length < 2)
        return { kind: "cluster", cluster: u.members[0] };
      // common type annotation across members, e.g. "gated delta-net"
      const types = u.members.map(c => {
        const m = (c.label || "").match(/\(([^)]+)\)/);
        return m ? m[1] : "";
      });
      const type = types.every(t => t === types[0]) ? types[0] : "";
      const noun = (u.members[0].label || "").startsWith("layer ")
        ? "layers" : "clusters";
      return { kind: "group", key: u.key, members: u.members,
        type, noun };
    });
  }

  renderClusters(graph, units, opts) {
    this.clear();
    const onExpand = opts.onExpand, onExpandGroup = opts.onExpandGroup;
    const aspect = this.svg.clientWidth / Math.max(1, this.svg.clientHeight - 80);
    const columns = Math.max(1, Math.round(Math.sqrt(units.length * aspect *
      (CLUSTER_H + CLUSTER_GAP) / (CLUSTER_W + CLUSTER_GAP))));
    units.forEach((u, i) => {
      const col = i % columns, row = Math.floor(i / columns);
      const x = col * (CLUSTER_W + CLUSTER_GAP);
      const y = row * (CLUSTER_H + CLUSTER_GAP);
      const g = el("g", { transform: `translate(${x},${y})` }, this.viewport);
      if (u.kind === "group") {
        const first = u.members[0];
        el("rect", { width: CLUSTER_W, height: CLUSTER_H,
          class: "cluster-box layer-group" }, g);
        const label = el("text", { x: 10, y: 22,
          class: "cluster-label group" }, g);
        label.textContent = truncate(
          `×${u.members.length} identical ${u.noun}`, 26);
        const sub1 = el("text", { x: 10, y: 42, class: "cluster-sub" }, g);
        sub1.textContent = truncate(u.type || first.label, 30);
        const top = (first.topCallees || []).slice(0, 3)
          .map(([name, n]) => `${truncate(name, 18)}×${n}`).join(", ");
        const sub2 = el("text", { x: 10, y: 58, class: "cluster-sub" }, g);
        sub2.textContent = truncate(top, 30);
        const sub3 = el("text", { x: 10, y: 74, class: "cluster-sub" }, g);
        sub3.textContent = `click to list ${u.members.length} members`;
        g.addEventListener("click", () => onExpandGroup(u));
        g.style.cursor = "pointer";
        return;
      }
      const c = u.cluster;
      el("rect", { width: CLUSTER_W, height: CLUSTER_H, class: "cluster-box" }, g);
      const label = el("text", { x: 10, y: 22, class: "cluster-label" }, g);
      label.textContent = truncate(c.label, 26);
      const sub1 = el("text", { x: 10, y: 42, class: "cluster-sub" }, g);
      sub1.textContent = `${c.launchCount} launches`;
      const top = (c.topCallees || []).slice(0, 3)
        .map(([name, n]) => `${truncate(name, 18)}×${n}`).join(", ");
      const sub2 = el("text", { x: 10, y: 58, class: "cluster-sub" }, g);
      sub2.textContent = truncate(top, 30);
      const sub3 = el("text", { x: 10, y: 74, class: "cluster-sub" }, g);
      sub3.textContent = "click to expand";
      g.addEventListener("click", () => onExpand(c.id));
      g.style.cursor = "pointer";
    });
    this.fit();
  }

  /* ---------------- command graph node view ---------------- */
  /* Container-aware layout: level columns hold items (nodes, select
     groups, parallel groups) stacked vertically in source order.
     Containers nest: parallel > select > nodes. */
  renderNodes(graph, clusterId, opts) {
    this.clear();
    const nodeById = {};
    graph.nodes.forEach(n => nodeById[n.id] = n);
    const cluster = graph.clusters.find(c => c.id === clusterId);
    if (!cluster) return;
    const inCluster = new Set(cluster.nodeIds);
    const nodes = graph.nodes.filter(n => inCluster.has(n.id));
    if (!nodes.length) return;

    const PAD = 10, LABEL_H = 18, ITEM_GAP = 14, UNIT_GAP = 10;

    // group lookups within this cluster
    const groups = (graph.groups || []).filter(g => g.cluster === clusterId);
    const groupById = {};
    groups.forEach(g => groupById[g.id] = g);
    const selectInParallel = {};
    groups.forEach(g => {
      if (g.kind !== "parallel") return;
      (g.units || []).forEach(u => {
        if (u.kind !== "node") selectInParallel[u.groupId] = g;
      });
    });

    // required width of an item (containers nest => wider)
    const itemWidth = (item) => {
      if (item.kind === "node") return NODE_W;
      if (item.kind === "select" || item.kind === "concurrent") {
        return NODE_W + 2 * PAD;
      }
      // parallel: widest unit + padding
      let w = NODE_W;
      for (const u of item.group.units) {
        const uw = u.kind === "node" ? NODE_W
          : itemWidth({ kind: "select", group: groupById[u.groupId] });
        w = Math.max(w, uw);
      }
      return w + 2 * PAD;
    };

    // top-level items per level, in source order
    const itemsByLevel = {};
    const seen = new Set();
    const pushItem = (lv, item, firstStmt) => {
      (itemsByLevel[lv] = itemsByLevel[lv] || []).push(
        { item, firstStmt });
    };
    for (const g of groups) {
      if (g.kind === "parallel") {
        const first = Math.min(...g.units.map(u =>
          u.kind === "node" ? nodeById[u.nodeId].stmtIndex
            : Math.min(...groupById[u.groupId].nodeIds.map(
                id => nodeById[id].stmtIndex))));
        pushItem(g.level, { kind: "parallel", group: g }, first);
        g.units.forEach(u => {
          if (u.kind === "node") seen.add(u.nodeId);
          else groupById[u.groupId].nodeIds.forEach(id => seen.add(id));
        });
      }
    }
    for (const g of groups) {
      if ((g.kind === "select" || g.kind === "concurrent") &&
          !selectInParallel[g.id]) {
        const first = Math.min(...g.nodeIds.map(id => nodeById[id].stmtIndex));
        pushItem(g.level ?? 0, { kind: g.kind, group: g }, first);
        g.nodeIds.forEach(id => seen.add(id));
      }
    }
    for (const n of nodes) {
      if (seen.has(n.id)) continue;
      pushItem(n.level, { kind: "node", node: n }, n.stmtIndex);
    }
    for (const lv in itemsByLevel) {
      itemsByLevel[lv].sort((a, b) => a.firstStmt - b.firstStmt);
    }

    // column pitch from the widest item
    let maxW = NODE_W;
    for (const lv in itemsByLevel) {
      for (const { item } of itemsByLevel[lv]) {
        maxW = Math.max(maxW, itemWidth(item));
      }
    }
    const COL_PITCH = maxW + COL_GAP;

    const edgeLayer = el("g", {}, this.viewport);
    const containerLayer = el("g", {}, this.viewport);
    const nodeLayer = el("g", {}, this.viewport);
    const pos = {};   // nodeId -> {x, y}

    const selected = opts.selected || new Set();
    const highlight = opts.highlight || "";

    const drawNode = (n, x, y) => {
      pos[n.id] = { x, y };
      const g = el("g", { transform: `translate(${x},${y})` }, nodeLayer);
      g.dataset.node = n.id;
      const isSel = selected.has(n.id);
      const isHl = highlight && (n.label || "").includes(highlight);
      el("rect", {
        width: NODE_W, height: NODE_H, rx: 5,
        class: `node-box ${n.kind}` + (isSel ? " selected" : "") +
               (isHl ? " highlight" : ""),
      }, g);
      const t1 = el("text", { x: 8, y: 15, class: "node-label" }, g);
      t1.textContent = truncate(n.label, 24);
      const t2 = el("text", { x: 8, y: 28, class: "node-sub" }, g);
      const writes = (n.writes || []).map(w => w.name).slice(0, 2).join(", ");
      t2.textContent = truncate(`L${n.line}` +
        (writes ? ` → ${writes}` : ""), 30);
      g.addEventListener("click", (ev) => {
        opts.onNodeClick(n, ev.shiftKey);
        ev.stopPropagation();
      });
      g.addEventListener("dblclick", (ev) => {
        if (opts.onNodeDblClick) opts.onNodeDblClick(n, ev.shiftKey);
        ev.stopPropagation();
      });
      return NODE_H;
    };

    const drawContainer = (x, y, w, h, label, kind) => {
      el("rect", {
        x, y, width: w, height: h, rx: 8,
        class: `group-box ${kind}`,
      }, containerLayer);
      const t = el("text", {
        x: x + 8, y: y + 13, class: `group-label ${kind}`,
      }, containerLayer);
      t.textContent = truncate(label, 40);
    };

    // layout one item at (x, y) with width w; returns height
    const layoutItem = (item, x, y, w) => {
      if (item.kind === "node") {
        return drawNode(item.node, x, y);
      }
      if (item.kind === "select" || item.kind === "concurrent") {
        const g = item.group;
        const members = g.nodeIds.map(id => nodeById[id])
          .sort((a, b) => a.stmtIndex - b.stmtIndex);
        let cy = y + LABEL_H;
        for (const m of members) {
          drawNode(m, x + PAD, cy);
          cy += NODE_H + 4;
        }
        const h = cy - y - 4 + PAD;
        drawContainer(x, y, w, h, g.label, g.kind);
        return h;
      }
      // parallel: stack units vertically inside a container
      const g = item.group;
      let cy = y + LABEL_H;
      for (const u of g.units) {
        if (u.kind === "node") {
          drawNode(nodeById[u.nodeId], x + PAD, cy);
          cy += NODE_H + UNIT_GAP;
        } else {
          const sub = { kind: "select", group: groupById[u.groupId] };
          cy += layoutItem(sub, x + PAD, cy, w - 2 * PAD) + UNIT_GAP;
        }
      }
      const h = cy - y - UNIT_GAP + PAD;
      drawContainer(x, y, w, h, g.label, "parallel");
      return h;
    };

    // lay out columns
    for (const lv in itemsByLevel) {
      const x = lv * COL_PITCH;
      let y = 0;
      for (const { item } of itemsByLevel[lv]) {
        y += layoutItem(item, x, y, itemWidth(item)) + ITEM_GAP;
      }
    }

    // edges (flow only), between node positions; no captions over arrows
    let maxRow = 0;
    for (const id in pos) maxRow = Math.max(maxRow, pos[id].y);
    for (const e of graph.edges) {
      if (!inCluster.has(e.from) || !inCluster.has(e.to)) continue;
      const a = pos[e.from], b = pos[e.to];
      if (!a || !b) continue;
      const x1 = a.x + NODE_W, y1 = a.y + NODE_H / 2;
      const x2 = b.x, y2 = b.y + NODE_H / 2;
      let d;
      if (x2 > x1) {
        const mx = (x1 + x2) / 2;
        d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
      } else {
        const dy = maxRow + NODE_H + 40;
        d = `M${x1},${y1} C${x1 + 40},${dy} ${x2 - 40},${dy} ${x2},${y2}`;
      }
      const hl = highlight && ((nodeById[e.from]?.label || "").includes(highlight) ||
        (nodeById[e.to]?.label || "").includes(highlight));
      el("path", { d, class: `edge flow${hl ? " highlight" : ""}` },
        edgeLayer);
    }
    // containers below edges below nodes: reorder layers
    this.viewport.insertBefore(containerLayer, edgeLayer);
    if (!opts.keepPosition) this.fit();
  }

  /* ---------------- kernel SSA dataflow view (v3) ---------------- */
  /* Drill-down navigation: one container level at a time with a
     breadcrumb (kernel > if %live > for ... > foreach x4 > ...).
     Click a container box to zoom into it; breadcrumb segments navigate
     back up. This avoids the width/height compounding of recursively
     nested boxes. Fold trivial ops, isomorphic sibling regions collapse
     into "foreach xN" groups, loop-carried edges are dashed. */
  renderKernel(kg, opts) {
    this.clear();
    if (this._kernelName !== kg.kernel) {
      this._kernelName = kg.kernel;
      this._kernelPath = [];
      this._expandedInstances = new Set();
    }
    const KW = 230, KH = 38, KCOL = 46, UNIT_GAP = 8;
    const SPLIT = 132, ROW1_H = 19;   // table layout: name | type / operation
    const PAD = 8, LABEL_H = 16, MAX_W = 1360;
    const INLINE_MAX = 3;   // regions with <= this many stmts are inlined
    const self = this;

    /* ---- fold trivial constructs ---- */
    const FOLD_OPS = new Set(["index.constant", "scalar.constant",
      "vector.splat", "vector.splati", "vector.splatf",
      "index.assume", "scalar.assume",
      // terminators define no SSA values; in a dataflow view they are
      // pure noise (region results belong to the opener statement)
      "scf.yield", "func.return"]);
    const fold = opts.fold !== false;
    let nodes = kg.nodes, edges = kg.edges;
    if (fold) {
      const hidden = new Set(nodes.filter(n =>
        FOLD_OPS.has(n.op) && n.kind !== "config").map(n => n.id));
      if (hidden.size) {
        const defOf = {}, nodeById0 = {};
        nodes.forEach(n => {
          nodeById0[n.id] = n;
          (n.results || []).forEach(r => defOf[r] = n.id);
        });
        const visibleAncestors = (nodeId, depth = 0) => {
          if (depth > 12) return [];
          if (!hidden.has(nodeId)) return [nodeId];
          const nd = nodeById0[nodeId];
          if (!nd) return [];
          let out = [];
          for (const ref of nd.operands || []) {
            const d = defOf[ref];
            if (d) out = out.concat(visibleAncestors(d, depth + 1));
          }
          return out;
        };
        const newEdges = [], seen = new Set();
        for (const e of edges) {
          if (hidden.has(e.from) && !hidden.has(e.to)) {
            for (const anc of visibleAncestors(e.from)) {
              const key = anc + "->" + e.to;
              if (!seen.has(key) && anc !== e.to) {
                seen.add(key);
                newEdges.push({ from: anc, to: e.to, kind: "ssa",
                  label: e.label });
              }
            }
          } else if (!hidden.has(e.from) && !hidden.has(e.to)) {
            newEdges.push(e);
          }
        }
        nodes = nodes.filter(n => !hidden.has(n.id));
        edges = newEdges;
      }
    }
    /* ---- loop-carried back-edges ----
       A scf.for body's scf.yield feeds the NEXT iteration's iter_arg.
       That feedback relation has no SSA edge of its own (yields define
       nothing), so synthesize it explicitly: producer of the yielded
       value -> the scf.for opener, labeled with the iter_arg name.
       Drawn dashed amber; excluded from level computation. */
    const carriedEdges = [];
    {
      // body-scope defs only: yields live in the device body, and the
      // launch-config prologue re-uses some names (separate SSA scope)
      const defOf0 = {};
      kg.nodes.forEach(n => {
        if (n.kind === "config") return;
        (n.results || []).forEach(r => { defOf0[r] = n.id; });
      });
      for (const n of kg.nodes) {
        if (n.op !== "scf.for" && n.op !== "scf.while") continue;
        const header = (n.extra && n.extra.header) || "";
        const iterArgs = [...header.matchAll(
          /[, (]\s*%([\w.]+)\s*=\s*%[\w.]+\s*:/g)].map(m => m[1]);
        if (!iterArgs.length) continue;
        const bodyKey = (n.regionIds || [])
          .concat([n.op + "@" + n.id.slice(1)]).join("/");
        for (const y of kg.nodes) {
          if (y.op !== "scf.yield") continue;
          if ((y.regionIds || []).join("/") !== bodyKey) continue;
          (y.operands || []).forEach((v, i) => {
            const src = defOf0[v];
            if (src && src !== n.id) {
              carriedEdges.push({ from: src, to: n.id,
                kind: "carried", label: iterArgs[i] || v });
            }
          });
        }
      }
    }
    if (carriedEdges.length) {
      const visible = new Set(nodes.map(n => n.id));
      // concat (never push): edges may alias the cached kg.edges array
      edges = edges.concat(carriedEdges.filter(e =>
        visible.has(e.from) && visible.has(e.to)));
    }
    const nodeById = {};
    nodes.forEach(n => nodeById[n.id] = n);

    /* ---- region tree ---- */
    const parseInstance = (iid) => {
      if (iid === "launch-config") return { op: "launch-config" };
      const m = iid.match(/^else\((.+)\)$/);
      if (m) return { op: "scf.else", elseOf: m[1] };
      const m2 = iid.match(/^([\w.]+)@(\d+)$/);
      if (m2) return { op: m2[1], opener: "n" + m2[2] };
      return { op: iid };
    };
    const tree = { key: "", path: [], op: "root", children: [], stmts: [],
      firstLine: 0 };
    const instances = { "": tree };
    for (const n of nodes) {
      const path = n.regionIds || [];
      let cur = tree, curPath = [];
      for (const iid of path) {
        curPath = curPath.concat([iid]);
        const key = curPath.join("/");
        if (!instances[key]) {
          const info = parseInstance(iid);
          const inst = { key, id: iid, path: curPath, op: info.op,
            opener: info.opener || null, elseOf: info.elseOf || null,
            parent: cur, children: [],
            stmts: [], firstLine: n.line };
          instances[key] = inst;
          cur.children.push(inst);
        }
        cur = instances[key];
        cur.firstLine = Math.min(cur.firstLine || n.line, n.line);
      }
      cur.stmts.push(n.id);
    }
    const sortTree = (t) => {
      t.children.sort((a, b) => a.firstLine - b.firstLine);
      t.children.forEach(sortTree);
    };
    sortTree(tree);
    const pruneEmpty = (t) => {
      t.children = t.children.filter(c => {
        pruneEmpty(c);
        return c.stmts.length || c.children.length;
      });
    };
    pruneEmpty(tree);

    /* ---- foreach detection: isomorphic sibling instances ---- */
    const signature = (inst) => {
      const plen = inst.path.length;
      const desc = nodes.filter(n => {
        const p = n.regionIds || [];
        return p.length >= plen && inst.path.every((v, i) => p[i] === v);
      });
      desc.sort((a, b) => a.line - b.line);
      return desc.map(n => [n.op,
        (n.regionIds || []).length - plen,
        (n.results || []).length, (n.operands || []).length].join(":")
      ).join(",");
    };
    const foreachOf = {}, foreachGroups = {};
    let fgCounter = 0;
    const walkForums = (t) => {
      const bySig = {};
      for (const c of t.children) {
        if (c.op === "scf.else" || c.op === "scf.then" ||
            c.op === "launch-config") continue;
        const sig = c.op + "|" + signature(c);
        (bySig[sig] = bySig[sig] || []).push(c);
      }
      for (const sig in bySig) {
        const members = bySig[sig];
        if (members.length >= 2) {
          const gid = "fg" + (fgCounter++);
          foreachGroups[gid] = { id: gid, parent: t, members };
          members.forEach(m => foreachOf[m.key] = gid);
        }
      }
      t.children.forEach(walkForums);
    };
    walkForums(tree);

    /* ---- closure: external inputs of every context ----
       For each region instance (and the root), the closure is the set of
       SSA refs used by its descendant statements whose definition lies
       OUTSIDE the instance. The launch-config prologue and the device
       body are separate SSA scopes (the body re-defines names like
       %c256), so resolution is scope-aware. Refs defined by folded-away
       nodes (constants, assumes, yields) resolve through to their
       nearest visible ancestor or block arg, so the list names real
       external inputs. */
    const nodeAll = {}, defBody = {}, defConfig = {};
    kg.nodes.forEach(n => {
      nodeAll[n.id] = n;
      const map = n.kind === "config" ? defConfig : defBody;
      (n.results || []).forEach(r => { map[r] = n.id; });
    });
    const visibleIds = new Set(nodes.map(n => n.id));
    const workloadArgs = new Set((kg.workloadArgs || []).map(a => a.name));
    const launchArgs = new Set((kg.launchArgs || []).map(a => a.name));
    const resolveCache = {};
    const resolveVisible = (ref, scope, depth = 0) => {
      if (depth > 12) return [];
      const key = scope + ":" + ref;
      if (resolveCache[key]) return resolveCache[key];
      const map = scope === "config" ? defConfig : defBody;
      const blockOk = scope === "config"
        ? workloadArgs.has(ref)
        : (launchArgs.has(ref) || workloadArgs.has(ref));
      const d = map[ref];
      let out;
      if (d === undefined) {
        out = blockOk ? [{ ref, id: null }] : [];
      } else if (visibleIds.has(d)) {
        out = [{ ref, id: d }];
      } else {
        out = [];
        const nd = nodeAll[d];
        const nscope = nd.kind === "config" ? "config" : "body";
        for (const r of nd.operands || [])
          out = out.concat(resolveVisible(r, nscope, depth + 1));
      }
      resolveCache[key] = out;
      return out;
    };
    const closureCache = {};
    const closureOf = (pathArr, memberSet) => {
      const prefix = (pathArr || []).join("/");
      // memberSet calls (run closures) are not cached: same prefix can be
      // queried with different sets (box vs. drilled-in copy 0)
      if (!memberSet && closureCache[prefix] !== undefined)
        return closureCache[prefix];
      const inCtx = memberSet
        ? (id) => memberSet.has(id)
        : (id) => {
            if (!prefix) return true;
            const p = (nodeAll[id].regionIds || []).join("/");
            return p === prefix || p.startsWith(prefix + "/");
          };
      const out = new Set();
      for (const n of kg.nodes) {
        if (!inCtx(n.id)) continue;
        const scope = n.kind === "config" ? "config" : "body";
        for (const ref of n.operands || []) {
          for (const src of resolveVisible(ref, scope)) {
            if (src.id === null) { out.add(src.ref); continue; }
            if (!inCtx(src.id)) out.add(src.ref);
          }
        }
      }
      const arr = [...out].sort();
      if (!memberSet) closureCache[prefix] = arr;
      return arr;
    };
    // closure of a container instance (runs use their member sets)
    const closureOfInst = (inst) => {
      if (inst.op === "run") return closureOf(inst.path, runMemberSets[inst.key]);
      if (inst.op === "scf.if" && inst.children.length) {
        // structural if group: inputs of the then/else branches plus the
        // condition itself (defined outside the branches)
        const s = new Set();
        inst.children.forEach(ch =>
          closureOfInst(ch).forEach(r => s.add(r)));
        const op = inst.opener ? nodeAll[inst.opener] : null;
        const prefixes = inst.children.map(ch => (ch.path || []).join("/"));
        if (op) for (const ref of op.operands || []) {
          for (const src of resolveVisible(ref, "body")) {
            if (src.id === null) { s.add(src.ref); continue; }
            const p = (nodeAll[src.id].regionIds || []).join("/");
            const inside = prefixes.some(px => px &&
              (p === px || p.startsWith(px + "/")));
            if (!inside) s.add(src.ref);
          }
        }
        return [...s].sort();
      }
      return closureOf(inst.path);
    };
    const fgClosureCache = {};
    const fgClosure = (gid) => {
      if (fgClosureCache[gid]) return fgClosureCache[gid];
      const s = new Set();
      foreachGroups[gid].members.forEach(m =>
        closureOfInst(m).forEach(r => s.add(r)));
      const arr = [...s].sort();
      fgClosureCache[gid] = arr;
      return arr;
    };
    // wrap ref names into display lines of at most maxChars, maxLines;
    // returns { lines, remaining } (refs not shown)
    const wrapRefs = (refs, maxChars, maxLines) => {
      const lines = [];
      let cur = "", used = 0;
      for (const r of refs) {
        const piece = (cur ? ", " : "") + r;
        if (cur && (cur + piece).length > maxChars) {
          lines.push(cur);
          cur = "";
          if (lines.length === maxLines) break;
        }
        cur = (cur ? cur + ", " : "") + r;
        used++;
      }
      if (cur && lines.length < maxLines) lines.push(cur);
      return { lines, remaining: refs.length - used };
    };

    /* ---- unrolled-run factorization ----
       Detect contiguous runs of direct statements that repeat N times with
       the same structure modulo SSA renaming (unrolled loops). A run whose
       varying constants form an arithmetic progression — e.g. a series of
       constants 0..n-1 or 1..n — is presented as a `for i in range(...)`
       loop; other runs as "×N unrolled copies". Each run becomes a virtual
       container: the parent view shows one box, drilling in shows copy 0
       (the other copies are renamings of it). Constant variation is only
       accepted when it forms one clean progression, so unrelated constants
       never group together. */
    const CONST_OPS = new Set(["index.constant", "scalar.constant",
      "vector.splat", "vector.splati", "vector.splatf"]);
    const refDef = {};                     // ref -> defining node id (body)
    kg.nodes.forEach(n => {
      if (n.kind === "config") return;
      (n.results || []).forEach(r => { refDef[r] = n.id; });
    });
    const refUses = {};                    // ref -> [node ids using it]
    kg.nodes.forEach(n => {
      (n.operands || []).forEach(r => {
        (refUses[r] = refUses[r] || []).push(n.id);
      });
    });
    const stripRefs = (t) => (t || "").replace(/%[\w.]+/g, "");
    // "… = index.constant 5 : index" -> { value: 5, rest: " : index" }
    const constValueOfNode = (n) => {
      const m = (n.text || "")
        .match(/=\s*\S+\s+(-?[\d.]+|true|false)\s*(.*)$/);
      if (!m) return null;
      const v = m[1] === "true" ? 1 : m[1] === "false" ? 0 : parseFloat(m[1]);
      return { value: v, rest: m[2] };
    };
    const sigCache = {};
    const strictSig = (n) => {
      if (sigCache[n.id] !== undefined) return sigCache[n.id];
      let sig;
      if (CONST_OPS.has(n.op)) {
        // constant definitions: normalize the value so a series of
        // constants 0..n-1 can be detected as a periodic run
        const cv = constValueOfNode(n);
        sig = n.op + "|#" + (cv ? cv.rest : stripRefs(n.text));
      } else {
        sig = n.op + "|" + stripRefs(n.text);
      }
      sigCache[n.id] = sig;
      return sig;
    };
    const fmtNum = (v) => Number.isInteger(v) ? String(v) : String(+v.toFixed(2));

    // verify copy 0 against copy m of a candidate run; state tracks the
    // constant progressions established so far (per operand slot)
    const makeVerifier = (list, start, period, maxCopies) => {
      const posOf = {};
      list.forEach((id, i) => { posOf[id] = i; });
      const spanEnd = start + maxCopies * period;
      const classify = (ref) => {
        const d = refDef[ref];
        if (d === undefined) return { cls: "block" };
        const dp = posOf[d];
        if (dp !== undefined && dp >= start && dp < spanEnd)
          return { cls: "inrun", pos: dp };
        const nd = nodeAll[d];
        if (CONST_OPS.has(nd.op)) {
          const cv = constValueOfNode(nd);
          // unparseable constant (splat of a ref, …): treat as transparent
          if (!cv) return { cls: "mappable" };
          return { cls: "const", op: nd.op, value: cv.value, rest: cv.rest };
        }
        return { cls: "mappable" };
      };
      const checkSlot = (state, slot, v0, vm, m) => {
        if (v0 === null || vm === null) return false;
        let s = state.slots[slot];
        if (m === 1) {
          const step = vm - v0;
          // descending constant series are unrelated parameters (e.g. per-head
          // thresholds 33, 30, 27), not loop indices — never factor those
          if (step < 0) return false;
          s = state.slots[slot] = { v0, step, slot };
          // every varying slot must follow its own arithmetic progression;
          // multiple distinct progressions are allowed (annotated on the box)
          if (step !== 0) state.varying.push(s);
          return true;
        }
        if (!s) return false;
        return vm === s.v0 + m * s.step;
      };
      const verifyPair = (m, state) => {
        const map = {};
        // phase 1: identify loop-carried slots — copy m consumes a def of
        // copy m-1 where copy 0 consumes an external/const init value
        // (an unrolled scf.for iter_args recurrence)
        const carrySlots = {};
        for (let k = 0; k < period; k++) {
          const a = nodeById[list[start + k]];
          const b = nodeById[list[start + m * period + k]];
          if (a.operands.length !== b.operands.length) continue;
          for (let j = 0; j < a.operands.length; j++) {
            const ca = classify(a.operands[j]), cb = classify(b.operands[j]);
            if (cb.cls === "inrun" && ca.cls !== "inrun") {
              const offB = cb.pos - start - m * period;
              if (offB >= -period && offB < 0)
                carrySlots[k + ":" + j] = offB + period;
            }
          }
        }
        for (let k = 0; k < period; k++) {
          const a = nodeById[list[start + k]];
          const b = nodeById[list[start + m * period + k]];
          if (a.op !== b.op) return false;
          const aConst = CONST_OPS.has(a.op), bConst = CONST_OPS.has(b.op);
          if (aConst !== bConst) return false;
          if (aConst) {
            const ca = constValueOfNode(a), cb = constValueOfNode(b);
            if (ca && cb) {
              if (ca.rest !== cb.rest) return false;
              if (!checkSlot(state, "s" + k, ca.value, cb.value, m))
                return false;
            } else if (stripRefs(a.text) !== stripRefs(b.text)) {
              // unparseable constant (splat of a ref, …): compare as text
              return false;
            }
          } else if (stripRefs(a.text) !== stripRefs(b.text)) return false;
          if (a.results.length !== b.results.length) return false;
          if (a.operands.length !== b.operands.length) return false;
          for (let i = 0; i < a.results.length; i++) {
            const ra = a.results[i], rb = b.results[i];
            if (map[ra] !== undefined && map[ra] !== rb) return false;
            map[ra] = rb;
          }
          for (let j = 0; j < a.operands.length; j++) {
            const ra = a.operands[j], rb = b.operands[j];
            const slot = k + ":" + j;
            if (carrySlots[slot] !== undefined) {
              // loop-carried slot: copy 0 uses the init ref, copy m uses
              // copy m-1's def; the mapping must stay consistent and the
              // init ref never enters the renaming map
              if (m === 1) state.carries[slot] = carrySlots[slot];
              else if (state.carries[slot] !== carrySlots[slot])
                return false;
              continue;
            }
            if (map[ra] !== undefined) {
              if (map[ra] !== rb) return false;
              continue;
            }
            const ca = classify(ra), cb = classify(rb);
            if (ca.cls === "inrun" || cb.cls === "inrun") {
              if (ca.cls !== "inrun" || cb.cls !== "inrun") return false;
              const offA = ca.pos - start, offB = cb.pos - start - m * period;
              if (offA < 0 || offA >= period || offB < 0 || offB >= period)
                return false;
              if (offA !== offB) return false;
              map[ra] = rb;
            } else if (ca.cls === "const" || cb.cls === "const") {
              if (ca.cls !== "const" || cb.cls !== "const") return false;
              if (ca.op !== cb.op || ca.rest !== cb.rest) return false;
              if (!checkSlot(state, k + ":" + j, ca.value, cb.value, m))
                return false;
            } else if (ca.cls === "block" || cb.cls === "block") {
              if (ra !== rb) return false;
            } else {
              map[ra] = rb;   // visible external / folded transparent
            }
          }
        }
        return true;
      };
      return { verifyPair };
    };

    const findRun = (list) => {
      const M = list.length;
      if (M < 4) return null;
      const posOf = {};
      list.forEach((id, i) => { posOf[id] = i; });
      const sigs = list.map(id => strictSig(nodeById[id]));
      const cands = [];
      for (let p = 1; p <= (M >> 1); p++) {
        let i = 0;
        while (i < M - p) {
          if (sigs[i] === sigs[i + p]) {
            let j = i;
            while (j < M - p && sigs[j] === sigs[j + p]) j++;
            // Align the run start to a whole number of periods: the
            // match-run [i, j) may begin mid-copy (e.g. a copy-0-only
            // statement shifts the phase), which would otherwise shadow
            // the aligned run inside it.
            const s = j - p * Math.floor((j - i) / p);
            const L = j + p - s;
            if (L % p === 0 && L / p >= 2 && L >= 4)
              cands.push({ start: s, period: p, maxCopies: L / p, cover: L });
            i = j;
          } else i++;
        }
      }
      if (!cands.length) return null;
      cands.sort((a, b) => b.cover - a.cover || a.period - b.period);
      let best = null;
      for (const c of cands) {
        const state = { slots: {}, varying: [], carries: {} };
        const v = makeVerifier(list, c.start, c.period, c.maxCopies);
        let copies = 1;
        for (let m = 1; m < c.maxCopies; m++) {
          if (v.verifyPair(m, state)) copies = m + 1;
          else break;
        }
        if (copies < 2) continue;
        // distinct progressions among the varying const slots
        const progs = new Map();   // "v0,step" -> count
        for (const s of state.varying) {
          const key = s.v0 + "," + s.step;
          progs.set(key, (progs.get(key) || 0) + 1);
        }
        let rangeSeq = null, extraSeries = [], canonical = false;
        if (progs.size) {
          // primary progression: prefer step 1 (index-like), then v0 in
          // {0,1}, then the one covering the most slots, then smallest v0
          const list2 = [...progs.entries()].map(([key, count]) => {
            const [v0, step] = key.split(",").map(Number);
            return { v0, step, count };
          });
          list2.sort((a, b) =>
            (b.step === 1) - (a.step === 1) ||
            ((b.v0 === 0 || b.v0 === 1) - (a.v0 === 0 || a.v0 === 1)) ||
            b.count - a.count || a.v0 - b.v0);
          rangeSeq = { v0: list2[0].v0, step: list2[0].step };
          extraSeries = list2.slice(1);
          canonical = rangeSeq.step === 1 &&
            (rangeSeq.v0 === 0 || rangeSeq.v0 === 1);
        }
        // carry safety: intermediate carried values must not escape the
        // run — only the last copy's value may be used outside (a real
        // loop yields its final iteration's value)
        const carryKeys = Object.keys(state.carries);
        if (carryKeys.length) {
          let safe = true;
          for (const slot of carryKeys) {
            const [k, j] = slot.split(":").map(Number);
            for (let jj = 0; jj < copies - 1 && safe; jj++) {
              const consumer =
                nodeById[list[c.start + (jj + 1) * c.period + k]];
              const ref = consumer.operands[j];
              const lo = c.start + jj * c.period;
              const hi = c.start + (jj + 2) * c.period;
              for (const u of refUses[ref] || []) {
                const up = posOf[u];
                if (up === undefined || up < lo || up >= hi) {
                  safe = false;
                  break;
                }
              }
            }
            if (!safe) break;
          }
          if (!safe) continue;
        }
        // canonical index series (0..n-1 / 1..n) may be short; other runs
        // need more copies and more coverage before we collapse them
        let minCopies = canonical ? 2 : 3;
        const minCover = canonical ? 4 : 6;
        // carried (recurrence) runs need >=3 copies even when a canonical
        // const series is present: a 2-link chain is a plain dependency,
        // not evidence of a loop (e.g. butterfly shuffle pairs)
        if (carryKeys.length) minCopies = Math.max(minCopies, 3);
        if (copies < minCopies || copies * c.period < minCover) continue;
        const cover = copies * c.period;
        if (!best || cover > best.cover ||
            (cover === best.cover && copies > best.copies) ||
            (cover === best.cover && copies === best.copies &&
             c.period < best.period)) {
          best = { start: c.start, period: c.period, copies, cover,
            rangeSeq, extraSeries, carries: state.carries };
        }
      }
      return best;
    };

    let runCounter = 0;
    const runMemberSets = {};   // run key -> Set(all copies' stmt ids)
    const runCopy0Sets = {};    // run key -> Set(copy 0 stmt ids)
    const makeRunInst = (parent, list, start, period, copies, rangeSeq,
                         extraSeries, carries) => {
      const memberIds = list.slice(start, start + copies * period);
      const copy0Ids = list.slice(start, start + period);
      const leaf = "run@" + (runCounter++);
      const path = parent.path.concat([leaf]);
      // display names for loop-carried variables: the common prefix of
      // the copy-0 and copy-1 defs minus trailing digits (la0/la1 -> la)
      const carryNames = [];
      if (carries) {
        for (const slot of Object.keys(carries)) {
          const [k, j] = slot.split(":").map(Number);
          const r1 = nodeById[list[start + period + k]].operands[j];
          const r2 = copies > 2
            ? nodeById[list[start + 2 * period + k]].operands[j] : null;
          let name = r1;
          if (r2) {
            let i = 0;
            while (i < r1.length && i < r2.length && r1[i] === r2[i]) i++;
            name = r1.slice(0, i).replace(/[_\d]+$/, "") || r1;
          }
          carryNames.push(name);
        }
      }
      // annotation for additional varying constant series beyond the
      // primary progression used in the title
      let annoText = "";
      if (extraSeries && extraSeries.length) {
        annoText = "consts: " + extraSeries.map(s => {
          const vals = [s.v0, s.v0 + s.step, s.v0 + 2 * s.step]
            .map(fmtNum).join(",");
          return vals + (copies > 3 ? ",…" : "");
        }).join("  ");
      }
      const inst = { key: path.join("/"), id: leaf, path, op: "run",
        opener: null, parent, children: [], stmts: [],
        firstLine: nodeById[copy0Ids[0]].line,
        runInfo: { period, copies, allStmtIds: memberIds,
          copy0AllIds: copy0Ids, rangeSeq, extraSeries: extraSeries || [],
          carries: carries || {}, carryNames, annoText,
          patternText: copy0Ids.slice(0, 3)
            .map(id => nodeById[id].op).join(", ") +
            (copy0Ids.length > 3 ? ", …" : "") } };
      const sub = factorList(inst, copy0Ids);
      inst.stmts = sub.stmts;
      inst.children = sub.runs;
      runMemberSets[inst.key] = new Set(memberIds);
      runCopy0Sets[inst.key] = new Set(copy0Ids);
      return inst;
    };
    const factorList = (parent, list) => {
      const best = findRun(list);
      if (!best) return { stmts: list, runs: [] };
      const before = list.slice(0, best.start);
      const after = list.slice(best.start + best.cover);
      const bRes = factorList(parent, before);
      const aRes = factorList(parent, after);
      const inst = makeRunInst(parent, list, best.start, best.period,
        best.copies, best.rangeSeq, best.extraSeries, best.carries);
      return { stmts: bRes.stmts.concat(aRes.stmts),
        runs: bRes.runs.concat([inst], aRes.runs) };
    };
    const factorTree = (t) => {
      t.children.forEach(factorTree);
      if (!t.stmts.length) return;
      const res = factorList(t, t.stmts);
      t.stmts = res.stmts;
      res.runs.forEach(r => t.children.push(r));
      t.children.sort((a, b) => a.firstLine - b.firstLine);
    };
    if (opts.factor !== false) factorTree(tree);

    /* ---- if-then-else structural grouping ----
       Each scf.if region instance becomes a structural group box: its
       statements move into a synthetic "then" wrapper and the else
       sibling is re-parented inside the group. The parent view then
       shows one `if <cond> → <results>` box, and drilling in shows the
       then and else branches as two clearly outlined boxes. inst.path
       (the regionIds prefix) is left untouched — closures and foreach
       signatures are path-based. Control openers are absorbed into
       their container boxes in unitsOf instead of rendering as plain
       command boxes. */
    const openerInst = {};   // opener node id -> its container instance
    const restructureIfs = (t) => {
      t.children.forEach(restructureIfs);
      for (const c of t.children.slice()) {
        if (c.op === "scf.if") {
          const elseInst = t.children.find(s =>
            s.op === "scf.else" && s.elseOf === c.id) || null;
          const thenW = { key: c.key + "/then", id: "then", path: c.path,
            op: "scf.then", opener: null, parent: c, children: c.children,
            stmts: c.stmts, firstLine: c.firstLine };
          thenW.children.forEach(ch => { ch.parent = thenW; });
          c.children = [thenW];
          c.stmts = [];
          if (elseInst) {
            t.children.splice(t.children.indexOf(elseInst), 1);
            elseInst.parent = c;
            c.children.push(elseInst);
          }
          if (c.opener) {
            openerInst[c.opener] = c;
            const opNode = nodeById[c.opener];
            if (opNode) c.firstLine = Math.min(c.firstLine, opNode.line);
          }
        } else if (c.opener) {
          openerInst[c.opener] = c;
        }
      }
      // else regions whose if instance was folded away entirely
      for (const c of t.children) {
        if (c.op !== "scf.else") continue;
        const ifKey = c.path.slice(0, -1).concat([c.elseOf]).join("/");
        if (!instances[ifKey]) c.orphanElse = true;
      }
      t.children.sort((a, b) => a.firstLine - b.firstLine);
    };
    restructureIfs(tree);

    /* ---- helpers ---- */
    // label of a structural if group: the condition and the results,
    // e.g. "if in0 → live0, token0" — never the raw opener command text
    const ifGroupLabel = (inst) => {
      const op = inst.opener ? nodeById[inst.opener] : null;
      let cond = "?";
      if (op) {
        if ((op.operands || []).length) cond = op.operands[0];
        else {
          const m = String((op.extra || {}).header || "")
            .match(/%?([\w.]+)/);
          if (m) cond = m[1];
        }
      }
      const res = op && (op.results || []).length
        ? " → " + op.results.join(", ") : "";
      return `if ${cond}${res}`;
    };
    const openerLabel = (inst) => {
      if (inst.op === "scf.else") {
        return inst.orphanElse ? "else (if folded away)" : "else";
      }
      if (inst.op === "scf.then") return "then";
      if (inst.op === "launch-config") return "launch config";
      if (inst.op === "scf.if") return ifGroupLabel(inst);
      if (inst.op === "run") {
        const ri = inst.runInfo;
        // loop-carried variables, capped for display
        const names = ri.carryNames || [];
        const carried = names.length
          ? (names.length > 3
              ? names.slice(0, 3).join(", ") + ", …"
              : names.join(", "))
          : "";
        if (ri.rangeSeq) {
          const { v0, step } = ri.rangeSeq;
          const base = step === 1
            ? `for i in range(${fmtNum(v0)}, ${fmtNum(v0 + ri.copies)})`
            : `for i in range(${fmtNum(v0)}, ${fmtNum(v0 + ri.copies * step)}, ${fmtNum(step)})`;
          return carried ? `${base} carrying ${carried}` : base;
        }
        return carried
          ? `×${ri.copies} copies carrying ${carried}`
          : `×${ri.copies} unrolled copies`;
      }
      const op = inst.opener ? nodeById[inst.opener] : null;
      if (!op) return inst.op;
      // strip the "%a, %b = " result prefix, the scf. op prefix and %
      // sigils: container titles should read as structure, not commands
      let t = op.text.replace(/\{$/, "").trim();
      t = t.replace(/^%[\w.]+(?:,\s*%[\w.]+)*\s*=\s*/, "")
        .replace(/^scf\./, "")
        .replace(/%([\w.]+)/g, "$1");
      return truncate(t, 44);
    };
    const countStmts = (inst) => {
      if (inst.op === "run")
        return inst.runInfo.copies * inst.runInfo.period;
      let n = inst.stmts.length;
      inst.children.forEach(c => n += countStmts(c));
      return n;
    };
    /* ---- inlined arithmetic expressions ----
       Simple binary arithmetic (index/scalar add, sub, mul, div, rem,
       scale, bitwise and/or/xor) renders as an expression in the op row
       instead of block notation: `((x1 + x2) / x3) * x4`. Single-use
       chains merge into one expression tree — a child inlines into its
       user only when its result has exactly one use in the whole graph
       and that user is an arithmetic op visible in the same view, so
       multi-use values and cross-context flows always stay separate
       boxes. Leaves are ref names; folded constants show their literal
       value (true/false for i1). */
    const ARITH_OPS = {
      "index.add": "+", "index.sub": "-", "index.mul": "*",
      "index.div": "/", "index.rem": "%", "index.scale": "*",
      "scalar.addf": "+", "scalar.subf": "-", "scalar.mulf": "*",
      "scalar.divf": "/", "scalar.addi": "+", "scalar.subi": "-",
      "scalar.muli": "*", "scalar.andi": "&", "scalar.ori": "|",
      "scalar.xori": "^",
    };
    const arithSym = (n) => {
      if (!n || n.results.length !== 1 || n.operands.length !== 2)
        return null;
      return ARITH_OPS[n.op] || null;
    };
    const arithLeaf = (ref) => {
      const d = refDef[ref];
      if (d !== undefined) {
        const nd = nodeAll[d];
        if (nd && CONST_OPS.has(nd.op)) {
          const cv = constValueOfNode(nd);
          if (cv) {
            if (/:\s*i1\b/.test(cv.rest))
              return cv.value ? "true" : "false";
            return fmtNum(cv.value);
          }
        }
      }
      return ref;
    };
    const mergeArithmetic = (units) => {
      const stmtUnits = new Map();
      units.forEach(u => {
        if (u.kind === "stmt" && !u.openInst) stmtUnits.set(u.id, u);
      });
      // inline single-use arithmetic chains visible in this view
      const inlinedInto = new Map();   // child node id -> parent node id
      stmtUnits.forEach((u, id) => {
        const n = nodeById[id];
        if (!arithSym(n)) return;
        const uses = refUses[n.results[0]] || [];
        if (uses.length !== 1) return;           // multi-use stays a box
        const userId = uses[0];
        if (!stmtUnits.has(userId)) return;      // user not in this view
        if (!arithSym(nodeById[userId])) return; // user not arithmetic
        if (nodeById[userId].operands.indexOf(n.results[0]) < 0) return;
        inlinedInto.set(id, userId);
      });
      const buildExpr = (id, depth) => {
        const n = nodeById[id];
        const sym = arithSym(n);
        if (!sym || depth > 64)
          return arithLeaf((n.results || [])[0] || "?");
        const parts = n.operands.map(ref => {
          const d = refDef[ref];
          if (d !== undefined && inlinedInto.get(d) === id)
            return buildExpr(d, depth + 1);
          return arithLeaf(ref);
        });
        const s = parts[0] + " " + sym + " " + parts[1];
        return depth === 0 ? s : "(" + s + ")";
      };
      const collectIds = (id, ids) => {
        nodeById[id].operands.forEach(ref => {
          const d = refDef[ref];
          if (d !== undefined && inlinedInto.get(d) === id) {
            ids.push(d);
            collectIds(d, ids);
          }
        });
      };
      const out = [];
      units.forEach(u => {
        if (u.kind !== "stmt" || u.openInst) { out.push(u); return; }
        if (inlinedInto.has(u.id)) return;       // inlined into its user
        if (!arithSym(nodeById[u.id])) { out.push(u); return; }
        const ids = [];
        collectIds(u.id, ids);
        const lines = [nodeById[u.id].line]
          .concat(ids.map(id => nodeById[id].line));
        u.expr = { text: buildExpr(u.id, 0), ids,
          minLine: Math.min(...lines), maxLine: Math.max(...lines) };
        out.push(u);
      });
      return out;
    };
    /* ---- rich if box: one box showing condition / then / else ---- */
    const IF_MAX_ROWS = 5;
    const ifRowText = (n) => {
      const sym = arithSym(n);
      const res = n.results.join(", ");
      let op;
      if (sym) {
        op = arithLeaf(n.operands[0]) + " " + sym + " " +
             arithLeaf(n.operands[1]);
      } else {
        op = inlineOpText(n) || n.op;
      }
      return truncate((res ? res + " = " : "") + op, 46);
    };
    const ifRowLine = (r) => r.kind === "stmt"
      ? nodeById[r.id].line : r.inst.firstLine;
    // sections of an if group: then/else branch contents as compact rows
    // (direct statements + child containers), capped with an overflow row
    const ifSections = (inst) => {
      if (inst._sections) return inst._sections;
      const sections = [];
      inst.children.forEach(ch => {
        const isElse = ch.op === "scf.else";
        const childOpeners = new Set(
          ch.children.map(c => c.opener).filter(Boolean));
        const rows = [];
        ch.stmts.forEach(id => {
          if (childOpeners.has(id)) return;   // shown as the container row
          rows.push({ kind: "stmt", id, text: ifRowText(nodeById[id]) });
        });
        ch.children.forEach(c => {
          rows.push({ kind: "inst", inst: c,
            text: "▸ " + openerLabel(c) + " · " + countStmts(c) + " ops" });
        });
        rows.sort((a, b) => ifRowLine(a) - ifRowLine(b));
        sections.push({ label: isElse ? "else" : "then", isElse,
          count: countStmts(ch), rows: rows.slice(0, IF_MAX_ROWS),
          more: Math.max(0, rows.length - IF_MAX_ROWS), child: ch });
      });
      inst._sections = sections;
      return sections;
    };
    /* ---- inline notation for common non-arithmetic ops ----
       buffer.view / loads / extract / slice render as subscripts
       (`x[0]`, `pv[0, bw, rr, jj]`), stores as assignments
       (`pv[0, wave] = b0_1`), scf.select as a ternary (`c ? a : b`),
       comparisons as infix expressions (`a < b`, `x != 0`), casts as
       C-style `(i32)x`, zero-operand ops as short name +
       annotation (`workgroup.id<y>`), and call-like ops (dot, mma,
       shuffle, reduce, func.call) as function notation. Parsed from the
       statement text so literal indices in the text are preserved;
       folded constants show as literals. */
    const INLINE_CALL_OPS = new Set([
      "vector.dot4i", "vector.dotf", "vector.mma", "vector.fmaf",
      "vector.reduce", "kernel.subgroup.shuffle", "kernel.subgroup.reduce",
      "kernel.workgroup.reduce", "func.call",
    ]);
    /* comparison predicates → infix symbols (index.cmp / scalar.cmpi / scalar.cmpf) */
    const CMP_SYMS = {
      eq: "==", oeq: "==", ne: "!=", one: "!=",
      ult: "<", olt: "<", slt: "<",
      ule: "<=", ole: "<=", sle: "<=",
      ugt: ">", ogt: ">", sgt: ">",
      uge: ">=", oge: ">=", sge: ">=",
    };
    const stripRefsInline = (str) =>
      str.replace(/%([\w.]+)/g, (m, ref) => arithLeaf(ref));
    const inlineOpText = (n) => {
      if (arithSym(n)) return null;          // arithmetic: expression merge
      if (n.extra && n.extra.header) return null;  // control openers keep labels
      const t = n.text || "";
      const s = t.replace(/^%[\w.]+(?:,\s*%[\w.]+)*\s*=\s*/, "");
      const om = s.match(/^([\w.]+(?:<[^>]*>)?)\s*/);
      if (!om) return null;
      const opToken = om[1];
      const rest = s.slice(om[0].length);
      const shortName = opToken.replace(/^(scf|index|scalar|vector|view|buffer|kernel)\./, "");
      let body = rest.split(" : ")[0];
      if (body.startsWith(":")) body = "";   // no operand part (0-operand ops)
      // constants show their literal value
      if (CONST_OPS.has(n.op) && n.operands.length === 0 && body) {
        return truncate(stripRefsInline(body), 46);
      }
      // scf.select → ternary
      if (n.op === "scf.select" && n.operands.length === 3) {
        return truncate(`${arithLeaf(n.operands[0])} ? ` +
          `${arithLeaf(n.operands[1])} : ${arithLeaf(n.operands[2])}`, 46);
      }
      // comparisons → infix expression: "index.cmp ult, %a, %b" → "a < b"
      if (/^(index|scalar)\.cmp/.test(n.op) && n.operands.length === 2) {
        const pm = rest.match(/^(\w+)/);
        const csym = pm && CMP_SYMS[pm[1]];
        if (csym) {
          return truncate(`${arithLeaf(n.operands[0])} ${csym} ` +
            `${arithLeaf(n.operands[1])}`, 46);
        }
      }
      // stores → assignment: "value, view[indices]" → "view[indices] = value"
      if (/\.store$/.test(n.op)) {
        const m = body.match(/^(%[\w.]+),\s*(%[\w.]+\[.*\])$/);
        if (m) return truncate(stripRefsInline(m[2] + " = " + m[1]), 46);
      }
      // casts: ": X to Y" → (Y)x
      const cm = rest.match(/^([\s\S]*?)\s*:\s*[^:]+?\s+to\s+([^:]+)$/);
      if (cm && n.operands.length === 1) {
        return truncate(`(${cm[2].trim()})${stripRefsInline(cm[1])}`, 46);
      }
      // subscript forms (buffer.view, loads, extract, slice)
      if (body.includes("[")) return truncate(stripRefsInline(body), 46);
      // zero-operand ops: short name + remainder (workgroup.id<y>, splati 5)
      if (n.operands.length === 0) {
        return truncate(shortName + (body ? " " + stripRefsInline(body) : ""), 46);
      }
      // call-like ops → function notation
      if (INLINE_CALL_OPS.has(n.op)) {
        let callee = shortName;
        if (n.op === "func.call") {
          const m2 = t.match(/@([\w.]+)/);
          callee = "@" + (m2 ? m2[1] : "call");
        }
        const shown = n.operands.slice(0, 3).map(arithLeaf).join(", ") +
          (n.operands.length > 3 ? ", …" : "");
        return truncate(`${callee}(${shown})`, 46);
      }
      return null;
    };
    const applyInlineNotation = (units) => {
      units.forEach(u => {
        if (u.kind !== "stmt" || u.openInst || u.expr) return;
        const text = inlineOpText(nodeById[u.id]);
        if (text) u.inline = { text };
      });
      return units;
    };
    const unitsOf = (t) => {
      // if-group view: show both branches' contents directly, tagged by
      // section for band rendering — no click-through then/else boxes
      if (t.op === "scf.if" && t.children.length) {
        const units = [];
        t.children.forEach(ch => {
          const section = ch.op === "scf.else" ? "else" : "then";
          unitsOf(ch).forEach(u => { u.section = section; units.push(u); });
        });
        units.sort((a, b) => a.line - b.line);
        return units;
      }
      // children that render as boxes: their control openers are absorbed
      // into the box instead of rendering as plain command boxes
      const rendersAsBox = (c) => {
        if (foreachOf[c.key] || c.op === "run") return true;
        // if-then-else structures are never flattened into loose commands
        if (c.op === "scf.if" || c.op === "scf.then" ||
            c.op === "scf.else") return true;
        return countStmts(c) > INLINE_MAX;
      };
      const boxed = new Set(t.children.filter(rendersAsBox));
      const units = [];
      for (const id of t.stmts) {
        const inst = openerInst[id];
        if (inst && boxed.has(inst)) continue;   // absorbed into the box
        const u = { kind: "stmt", id, line: nodeById[id].line };
        // opener whose container lives elsewhere (e.g. inside a run
        // copy): render as a structural marker that jumps to it
        if (inst) u.openInst = inst;
        units.push(u);
      }
      const seenFg = new Set();
      // inline trivial regions (<= INLINE_MAX descendant stmts) into the
      // parent view instead of rendering them as clickable boxes;
      // run containers are never flattened (they would hide copies 1..N)
      const flatten = (inst) => {
        const ids = [];
        const keep = [];
        const collect = (x) => {
          x.stmts.forEach(id => ids.push(id));
          x.children.forEach(c => {
            // runs and if-then-else structures are never flattened into
            // loose commands — they stay boxes at this level
            if (c.op === "run" || c.op === "scf.if" || c.op === "scf.then" ||
                c.op === "scf.else") keep.push(c);
            else collect(c);
          });
        };
        collect(inst);
        ids.sort((a, b) => nodeById[a].line - nodeById[b].line);
        ids.forEach(id => {
          const inst2 = openerInst[id];
          if (inst2 && boxed.has(inst2)) return;   // absorbed into its box
          const u = { kind: "stmt", id, line: nodeById[id].line };
          if (inst2) u.openInst = inst2;
          units.push(u);
        });
        keep.forEach(c => units.push(
          { kind: "inst", inst: c, line: c.firstLine }));
      };
      for (const c of t.children) {
        const gid = foreachOf[c.key];
        if (gid) {
          if (seenFg.has(gid)) continue;
          seenFg.add(gid);
          units.push({ kind: "foreach", gid, line: c.firstLine });
        } else if (!rendersAsBox(c)) {
          flatten(c);
        } else {
          units.push({ kind: "inst", inst: c, line: c.firstLine });
        }
      }
      const merged = mergeArithmetic(units);
      const withInline = applyInlineNotation(merged);
      withInline.sort((a, b) => a.line - b.line);
      return withInline;
    };
    const unitMapFor = (t, units) => {
      const map = {};
      for (const u of units) {
        if (u.kind === "stmt") {
          map[u.id] = u;
          if (u.expr && u.expr.ids)
            u.expr.ids.forEach(id => { map[id] = u; });
          continue;
        }
        if (u.kind === "inst" && u.inst.op === "run") {
          // all copies map to the run unit so edges from any copy aggregate
          u.inst.runInfo.allStmtIds.forEach(id => map[id] = u);
          continue;
        }
        const roots = u.kind === "foreach"
          ? foreachGroups[u.gid].members : [u.inst];
        const collect = (inst) => {
          inst.stmts.forEach(id => map[id] = u);
          inst.children.forEach(collect);
        };
        roots.forEach(r => {
          // the control opener belongs to this box too (it is absorbed
          // into the container rather than rendered as a command)
          if (r.opener) map[r.opener] = u;
          collect(r);
        });
      }
      return map;
    };
    const localLevels = (t, units) => {
      const unitOfStmt = unitMapFor(t, units);
      const idx = new Map(units.map((u, i) => [u, i]));
      const preds = units.map(() => []);
      for (const e of edges) {
        if (e.kind === "carried") continue;  // feedback, not feed-forward
        const ua = unitOfStmt[e.from], ub = unitOfStmt[e.to];
        if (ua && ub && ua !== ub) preds[idx.get(ub)].push(idx.get(ua));
      }
      const lv = units.map(() => 0);
      units.forEach((u, i) => {
        for (const p of preds[i]) lv[i] = Math.max(lv[i], lv[p] + 1);
      });
      return lv;
    };

    /* ---- current container from navigation path ---- */
    let current = tree;
    for (const key of this._kernelPath) {
      const next = current.children.find(c => c.key === key);
      if (!next) { this._kernelPath = []; current = tree; break; }
      current = next;
    }
    const navigate = (inst) => {
      // build path from root to inst
      const path = [];
      let c = inst;
      while (c && c !== tree) { path.unshift(c.key); c = c.parent; }
      self._kernelPath = path;
      opts.onRerender && opts.onRerender();
    };

    /* ---- breadcrumb ---- */
    let crumb = document.getElementById("kernelCrumb");
    if (!crumb) {
      crumb = document.createElement("div");
      crumb.id = "kernelCrumb";
      crumb.className = "kernel-crumb";
      document.getElementById("canvas").appendChild(crumb);
    }
    crumb.hidden = false;
    crumb.innerHTML = "";
    const segs = [{ label: kg.kernel, inst: null }];
    let c = current;
    const chain = [];
    while (c && c !== tree) { chain.unshift(c); c = c.parent; }
    chain.forEach(inst => segs.push({ label: openerLabel(inst), inst }));
    if (current.op === "run") {
      // note which copy is being shown inside a run container
      const ri = current.runInfo;
      segs[segs.length - 1].label += ri.rangeSeq
        ? ` · showing i=${fmtNum(ri.rangeSeq.v0)}`
        : ` · showing copy 1 of ${ri.copies}`;
    }
    segs.forEach((s, i) => {
      if (i > 0) {
        const sep = document.createElement("span");
        sep.textContent = " › ";
        sep.className = "crumb-sep";
        crumb.appendChild(sep);
      }
      const b = document.createElement("button");
      b.className = "crumb-seg" + (i === segs.length - 1 ? " current" : "");
      b.textContent = truncate(s.label, 40);
      if (i < segs.length - 1) {
        b.addEventListener("click", () => {
          if (s.inst === null) { self._kernelPath = []; }
          else {
            const path = [];
            let c2 = s.inst;
            while (c2 && c2 !== tree) { path.unshift(c2.key); c2 = c2.parent; }
            self._kernelPath = path;
          }
          opts.onRerender && opts.onRerender();
        });
      }
      crumb.appendChild(b);
    });

    /* ---- closure bar: external inputs of the CURRENT context ---- */
    let cbar = document.getElementById("kernelClosure");
    if (!cbar) {
      cbar = document.createElement("div");
      cbar.id = "kernelClosure";
      cbar.className = "kernel-closure";
      document.getElementById("canvas").appendChild(cbar);
    }
    cbar.hidden = false;
    cbar.style.top = crumb.offsetHeight + "px";
    const curClosure = current.op === "run"
      ? closureOf(current.path, runCopy0Sets[current.key])
      : closureOfInst(current);
    const MAXCL = 14;
    cbar.innerHTML = "";
    const cb = document.createElement("b");
    cb.textContent = "External inputs  ";
    cbar.appendChild(cb);
    cbar.appendChild(document.createTextNode(
      curClosure.length
        ? curClosure.slice(0, MAXCL).join(", ") +
          (curClosure.length > MAXCL
            ? `  +${curClosure.length - MAXCL} more` : "")
        : "(none — self-contained)"));

    /* ---- render current level ---- */
    const bandLayer = el("g", {}, this.viewport);   // if-section bands (bottom)
    const edgeLayer = el("g", {}, this.viewport);
    const boxLayer = el("g", {}, this.viewport);
    const nodeLayer = el("g", {}, this.viewport);
    const pos = {};        // stmt id -> {x, y} (stmts only)
    const unitPos = {};    // unit -> {x, y, w, h}
    // neutral kinds render white (gray is unreadable on dark backgrounds)
    const LIGHT_KINDS = new Set(["index", "scalar", "other", "buffer"]);
    const selected = opts.selected || new Set();

    // result type parsed from the statement text (replaces line numbers)
    const resultType = (n) => {
      const t = n.text || "";
      const arrow = t.lastIndexOf("->");
      if (arrow >= 0) {
        return t.slice(arrow + 2).trim().replace(/[(){}]/g, "").trim();
      }
      const colon = t.lastIndexOf(":");
      if (colon >= 0) return t.slice(colon + 1).trim().split(",")[0].trim();
      return "";
    };

    // arrowhead markers (once per SVG document)
    if (!this.svg.querySelector("defs")) {
      const defs = el("defs", {}, this.svg);
      const mk = (id, color) => {
        const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9,
          refY: 5, markerWidth: 7, markerHeight: 7,
          orient: "auto-start-reverse" }, defs);
        el("path", { d: "M0,0 L10,5 L0,10 z", fill: color }, m);
      };
      mk("arrow", "var(--data)");
      mk("arrow-carried", "var(--warn)");
    }

    const units = unitsOf(current);
    const lvs = units.length ? localLevels(current, units) : [];
    const unitOfStmt = units.length ? unitMapFor(current, units) : {};

    // unit geometry (memoized; container heights grow with closure lines)
    const BOX_W = 260, FG_ROW_H = 24;
    const CL_MAX_CHARS = 40, CL_MAX_LINES = 2;
    const unitGeom = (u) => {
      if (u._geom) return u._geom;
      let g;
      if (u.kind === "stmt" && (u.expr || u.inline)) {
        // inlined box (expression tree or inline notation): width follows
        // the text length
        const len = (u.expr ? u.expr.text : u.inline.text).length;
        g = { w: Math.min(440, Math.max(KW, 18 + len * 6)), h: KH };
      } else if (u.kind === "stmt" && u.openInst) {
        // structural marker for a control opener whose container lives
        // elsewhere (e.g. inside a run copy)
        g = { w: BOX_W, h: 36 };
      } else if (u.kind === "stmt") {
        g = { w: KW, h: KH };
      } else if (u.kind === "foreach") {
        const fg = foreachGroups[u.gid];
        u._cl = wrapRefs(fgClosure(u.gid), CL_MAX_CHARS, CL_MAX_LINES);
        g = { w: BOX_W + 2 * PAD,
          h: LABEL_H + u._cl.lines.length * 10 +
             fg.members.length * FG_ROW_H + PAD };
      } else if (u.inst.op === "scf.if" && u.inst.children.length) {
        // rich if box: condition header + closure + then/else sections
        const sections = ifSections(u.inst);
        u._ifSections = sections;
        u._cl = wrapRefs(closureOfInst(u.inst), CL_MAX_CHARS, CL_MAX_LINES);
        let h = 24 + u._cl.lines.length * 10 + 4;
        sections.forEach(s => {
          h += 15 + s.rows.length * 13 + (s.more ? 13 : 0) + 5;
        });
        g = { w: 330, h };
      } else {
        const isRun = u.inst.op === "run";
        u._cl = wrapRefs(closureOfInst(u.inst), CL_MAX_CHARS, CL_MAX_LINES);
        // run boxes carry extra lines under the title: pattern, and an
        // annotation when extra constant series vary beyond the primary
        const anno = isRun && u.inst.runInfo.annoText ? 10 : 0;
        g = { w: BOX_W,
          h: 20 + (isRun ? 10 + anno : 0) + u._cl.lines.length * 10 + 14 };
      }
      u._geom = g;
      return g;
    };

    // level columns with row wrapping; laid out per section when the view
    // is an if group, so the then/else bands stack instead of overlapping
    const layoutBlock = (blockUnits, blockLvs, startY) => {
      const cols = {};
      blockUnits.forEach((u, i) => {
        (cols[blockLvs[i]] = cols[blockLvs[i]] || []).push(u);
      });
      const lvKeys = Object.keys(cols).map(Number).sort((a, b) => a - b);
      let rowX = PAD, rowY = startY, rowH = 0;
      const out = [];
      lvKeys.forEach((lv) => {
        const members = cols[lv];
        const colW = Math.max(...members.map(u => unitGeom(u).w));
        let colH = 0;
        const offs = members.map(u => {
          const g = unitGeom(u);
          const o = { u, g, y: colH };
          colH += g.h + UNIT_GAP;
          return o;
        });
        colH -= UNIT_GAP;
        if (rowX > PAD && rowX + colW > MAX_W) {
          rowY += rowH + UNIT_GAP; rowX = PAD; rowH = 0;
        }
        offs.forEach(({ u, g, y }) => {
          out.push({ u, g, x: rowX, y: rowY + y });
        });
        rowX += colW + KCOL;
        rowH = Math.max(rowH, colH);
      });
      return { placements: out, bottom: rowY + rowH };
    };
    let placements;
    if (current.op === "scf.if" && current.children.length) {
      const thenUnits = [], elseUnits = [], thenLvs = [], elseLvs = [];
      units.forEach((u, i) => {
        if (u.section === "else") { elseUnits.push(u); elseLvs.push(lvs[i]); }
        else { thenUnits.push(u); thenLvs.push(lvs[i]); }
      });
      const thenBlock = layoutBlock(thenUnits, thenLvs, PAD + 30);
      const elseBlock = layoutBlock(elseUnits, elseLvs, thenBlock.bottom + 40);
      placements = thenBlock.placements.concat(elseBlock.placements);
    } else {
      placements = layoutBlock(units, lvs, PAD + 30).placements;
    }

    // section bands (if-group views): outline each branch's units so the
    // then/else structure is visible without click-through boxes
    const secPlacements = {};
    placements.forEach(p => {
      if (!p.u.section) return;
      (secPlacements[p.u.section] = secPlacements[p.u.section] || []).push(p);
    });
    Object.keys(secPlacements).forEach(s => {
      const ps = secPlacements[s];
      const minX = Math.min(...ps.map(p => p.x)) - 14;
      const minY = Math.min(...ps.map(p => p.y)) - 30;
      const maxX = Math.max(...ps.map(p => p.x + p.g.w)) + 14;
      const maxY = Math.max(...ps.map(p => p.y + p.g.h)) + 14;
      el("rect", { x: minX, y: minY, width: maxX - minX, height: maxY - minY,
        rx: 10, class: "if-band " + s }, bandLayer);
      const t = el("text", { x: minX + 10, y: minY + 16,
        class: "if-band-label " + s }, bandLayer);
      t.textContent = s;
    });

    // draw units
    placements.forEach(({ u, g, x, y }) => {
      unitPos[u] = { x, y, w: g.w, h: g.h };
      if (u.kind === "stmt" && u.openInst) {
        // control opener whose container lives elsewhere (e.g. inside a
        // run copy): a structural marker that jumps to the container
        // instead of a plain command box
        const n = nodeById[u.id];
        pos[n.id] = { x, y, w: g.w, h: g.h };
        const gg = el("g", { transform: `translate(${x},${y})` }, boxLayer);
        el("rect", { width: g.w, height: g.h, rx: 6,
          class: "kcontainer opener-marker" }, gg);
        const t = el("text", { x: 8, y: 14, class: "kcontainer-label" }, gg);
        t.textContent = truncate(openerLabel(u.openInst), 40);
        const t2 = el("text", { x: 8, y: g.h - 6, class: "node-sub" }, gg);
        t2.textContent = "structure — click to open";
        gg.addEventListener("click", (ev) => {
          navigate(u.openInst);
          ev.stopPropagation();
        });
        gg.style.cursor = "pointer";
        return;
      }
      if (u.kind === "stmt" && (u.expr || u.inline)) {
        // inlined box: arithmetic expression tree or inline notation for
        // common ops (subscripts, ternaries, casts, calls)
        const n = nodeById[u.id];
        const isExpr = !!u.expr;
        const text = isExpr ? u.expr.text : u.inline.text;
        const w = g.w;
        pos[n.id] = { x, y, w, h: KH };
        if (isExpr) (u.expr.ids || []).forEach(id => {
          pos[id] = { x, y, w, h: KH };
        });
        const gg = el("g", { transform: `translate(${x},${y})` }, nodeLayer);
        gg.dataset.node = n.id;
        const isSel = selected.has(n.id);
        const light = LIGHT_KINDS.has(n.kind);
        const kind = isExpr ? "expr" : "inline";
        el("rect", {
          width: w, height: KH,
          class: `kernel-op ${kind} ${n.kind}` + (light ? " light" : "") +
                 (isSel ? " sel" : ""),
          fill: "var(--op, var(--panel2))",
          stroke: isSel ? "var(--warn)" : "var(--border)",
          "stroke-width": isSel ? 2.5 : 1,
        }, gg);
        const dark = light ? " dark" : "";
        if (w > SPLIT + 30) {
          el("line", { x1: SPLIT, y1: 3, x2: SPLIT, y2: ROW1_H - 3,
            class: "kt-div" + dark }, gg);
        }
        el("line", { x1: 3, y1: ROW1_H, x2: w - 3, y2: ROW1_H,
          class: "kt-div" + dark }, gg);
        const t1 = el("text", { x: 6, y: 13, class: "kt-name" + dark }, gg);
        t1.textContent = truncate(n.results.join(","), 20);
        const t2 = el("text", { x: SPLIT + 6, y: 13,
          class: "kt-type" + dark }, gg);
        t2.textContent = truncate(resultType(n), 17);
        const t3 = el("text", { x: 6, y: 32, class: `kt-op ${kind}` + dark }, gg);
        t3.textContent = truncate(text, Math.max(8, Math.floor((w - 12) / 6)));
        gg.addEventListener("click", (ev) => {
          opts.onNodeClick(n, ev.shiftKey, isExpr ? u.expr : undefined);
          ev.stopPropagation();
        });
        gg.addEventListener("dblclick", (ev) => {
          if (opts.onNodeDblClick) opts.onNodeDblClick(n);
          ev.stopPropagation();
        });
        return;
      }
      if (u.kind === "stmt") {
        const n = nodeById[u.id];
        pos[n.id] = { x, y, w: KW, h: KH };
        const isCall = n.op === "func.call";
        const light = LIGHT_KINDS.has(n.kind);
        let label = n.op;
        if (isCall) {
          const m = (n.text || "").match(/@([\w.]+)/);
          label = "ƒ " + (m ? m[1] : "call");
        } else if (n.extra && n.extra.header && n.op.startsWith("scf.")) {
          // control openers: show the condition / loop bounds so the box
          // says what it tests (result types already appear in row 1)
          let h = String(n.extra.header)
            .replace(/%([\w.]+)/g, "$1").replace(/\{\s*$/, "").trim();
          const arrow = h.indexOf("->");
          if (arrow >= 0) h = h.slice(0, arrow).trim();
          label = n.op.replace(/^scf\./, "") + (h ? " " + h : "");
        }
        const gg = el("g", { transform: `translate(${x},${y})` }, nodeLayer);
        gg.dataset.node = n.id;
        const isSel = selected.has(n.id);
        el("rect", {
          width: KW, height: KH,
          class: `kernel-op ${n.kind}` + (light ? " light" : "") +
                 (isCall ? " call" : ""),
          fill: "var(--op, var(--panel2))",
          stroke: isSel ? "var(--warn)" : "var(--border)",
          "stroke-width": isSel ? 2.5 : (isCall ? 1.8 : 1),
        }, gg);
        const dark = light ? " dark" : "";
        // table dividers: column split within row 1, then the row split
        el("line", { x1: SPLIT, y1: 3, x2: SPLIT, y2: ROW1_H - 3,
          class: "kt-div" + dark }, gg);
        el("line", { x1: 3, y1: ROW1_H, x2: KW - 3, y2: ROW1_H,
          class: "kt-div" + dark }, gg);
        // row 1: result variable name (no %) | its type
        const t1 = el("text", { x: 6, y: 13,
          class: "kt-name" + dark }, gg);
        t1.textContent = truncate(n.results.join(","), 20);
        const t2 = el("text", { x: SPLIT + 6, y: 13,
          class: "kt-type" + dark }, gg);
        // no results -> no result type (the text's trailing ": (...)" then
        // lists argument types, which must not leak into this cell)
        t2.textContent = n.results.length
          ? truncate(resultType(n), 17) : "";
        // row 2: the operation
        const t3 = el("text", { x: 6, y: 32,
          class: "kt-op" + dark }, gg);
        t3.textContent = truncate(label, 32);
        gg.addEventListener("click", (ev) => {
          opts.onNodeClick(n, ev.shiftKey);
          ev.stopPropagation();
        });
        gg.addEventListener("dblclick", (ev) => {
          if (opts.onNodeDblClick) opts.onNodeDblClick(n);
          ev.stopPropagation();
        });
      } else if (u.kind === "inst" && u.inst.op === "scf.if" &&
                 u.inst.children.length) {
        // rich structural if box: condition header, closure, and the
        // then/else branch contents as sections — one box, no click-through
        const inst = u.inst;
        const sections = u._ifSections || ifSections(inst);
        const gg = el("g", { transform: `translate(${x},${y})` }, boxLayer);
        el("rect", { width: g.w, height: g.h, rx: 6,
          class: "kcontainer if rich" }, gg);
        const t = el("text", { x: 8, y: 14, class: "kcontainer-label if" }, gg);
        t.textContent = truncate(openerLabel(inst), 46);
        const cl = u._cl || { lines: [], remaining: 0 };
        let y0 = 26;
        cl.lines.forEach((ln, i) => {
          const ct = el("text", { x: 8, y: y0 + i * 10, class: "kclosure" }, gg);
          let txt = (i === 0 ? "in: " : "     ") + ln;
          if (i === cl.lines.length - 1 && cl.remaining > 0)
            txt += ` +${cl.remaining}`;
          ct.textContent = txt;
        });
        y0 += cl.lines.length * 10 + 4;
        sections.forEach(s => {
          const lt = el("text", { x: 8, y: y0 + 10,
            class: "if-sec-label " + (s.isElse ? "else" : "then") }, gg);
          lt.textContent = `${s.label} · ${s.count} ops`;
          let ry = y0 + 24;
          s.rows.forEach(r => {
            const rt = el("text", { x: 14, y: ry,
              class: "if-row" + (r.kind === "inst" ? " inst" : "") }, gg);
            rt.textContent = truncate(r.text, 48);
            rt.style.cursor = "pointer";
            if (r.kind === "inst") {
              rt.addEventListener("click", (ev) => {
                navigate(r.inst);
                ev.stopPropagation();
              });
            } else {
              rt.addEventListener("click", (ev) => {
                opts.onNodeClick(nodeById[r.id], ev.shiftKey);
                ev.stopPropagation();
              });
            }
            ry += 13;
          });
          if (s.more) {
            const mt = el("text", { x: 14, y: ry, class: "if-row more" }, gg);
            mt.textContent = `+${s.more} more — click to zoom`;
            mt.style.cursor = "pointer";
            mt.addEventListener("click", (ev) => {
              navigate(inst);
              ev.stopPropagation();
            });
            ry += 13;
          }
          y0 = ry + 5;
        });
        gg.addEventListener("click", (ev) => {
          navigate(inst);
          ev.stopPropagation();
        });
        gg.style.cursor = "pointer";
      } else if (u.kind === "inst") {
        const inst = u.inst;
        const isRun = inst.op === "run";
        const gg = el("g", { transform: `translate(${x},${y})` }, boxLayer);
        el("rect", { width: g.w, height: g.h, rx: 6,
          class: `kcontainer ${isRun ? "run" : inst.op.replace("scf.", "")}` },
          gg);
        const t = el("text", { x: 8, y: 13,
          class: "kcontainer-label" + (isRun ? " run" : "") }, gg);
        t.textContent = truncate(openerLabel(inst), 40);
        let clY = 25;
        if (isRun) {
          // pattern line: the operations of one copy
          const pt = el("text", { x: 8, y: 25, class: "kpattern" }, gg);
          pt.textContent = truncate(inst.runInfo.patternText, 46);
          clY = 35;
          if (inst.runInfo.annoText) {
            const at = el("text", { x: 8, y: 35, class: "kpattern" }, gg);
            at.textContent = truncate(inst.runInfo.annoText, 46);
            clY = 45;
          }
        }
        // closure: the external inputs this context needs
        const cl = u._cl || { lines: [], remaining: 0 };
        cl.lines.forEach((ln, i) => {
          const ct = el("text", { x: 8, y: clY + i * 10,
            class: "kclosure" }, gg);
          let txt = (i === 0 ? "in: " : "     ") + ln;
          if (i === cl.lines.length - 1 && cl.remaining > 0)
            txt += ` +${cl.remaining}`;
          ct.textContent = txt;
        });
        const t2 = el("text", { x: 8, y: g.h - 5, class: "node-sub" }, gg);
        if (isRun) {
          t2.textContent =
            `${inst.runInfo.copies} × ${inst.runInfo.period} ops — click to zoom in`;
        } else if (inst.op === "scf.if" && inst.children.length) {
          // structural if group: outline the branch sizes
          t2.textContent = inst.children.map(ch =>
            `${ch.op === "scf.then" ? "then" : "else"} ${countStmts(ch)} ops`
          ).join(" · ") + " — click to zoom in";
        } else {
          t2.textContent = `${countStmts(inst)} ops — click to zoom in`;
        }
        gg.addEventListener("click", (ev) => {
          navigate(inst);
          ev.stopPropagation();
        });
        gg.style.cursor = "pointer";
      } else {
        // foreach group box with member rows
        const fg = foreachGroups[u.gid];
        const gg = el("g", { transform: `translate(${x},${y})` }, boxLayer);
        el("rect", { width: g.w, height: g.h, rx: 6,
          class: "kcontainer foreach" }, gg);
        const t = el("text", { x: 8, y: 13,
          class: "kcontainer-label foreach" }, gg);
        t.textContent = truncate(
          `foreach ×${fg.members.length} identical: ` +
          openerLabel(fg.members[0]), 40);
        const cl = u._cl || { lines: [], remaining: 0 };
        cl.lines.forEach((ln, i) => {
          const ct = el("text", { x: 8, y: 25 + i * 10,
            class: "kclosure" }, gg);
          let txt = (i === 0 ? "in: " : "     ") + ln;
          if (i === cl.lines.length - 1 && cl.remaining > 0)
            txt += ` +${cl.remaining}`;
          ct.textContent = txt;
        });
        const rowY0 = LABEL_H + cl.lines.length * 10;
        fg.members.forEach((m, i) => {
          const ry = rowY0 + i * FG_ROW_H;
          const row = el("g", { transform: `translate(4,${ry})` }, gg);
          el("rect", { width: g.w - 8, height: FG_ROW_H - 3, rx: 3,
            class: "kernel-ph" }, row);
          const rt = el("text", { x: 6, y: 14, class: "kernel-ph-label" },
            row);
          rt.textContent = truncate(
            `${i + 1}. ${openerLabel(m)} (${countStmts(m)} ops)`, 38);
          row.addEventListener("click", (ev) => {
            navigate(m);
            ev.stopPropagation();
          });
          row.style.cursor = "pointer";
        });
      }
    });

    /* ---- edges: stmt-level and unit-level (aggregated between boxes),
       all with arrowheads, no captions over the arrows ---- */
    const drawn = new Set();
    for (const e of edges) {
      const ua = unitOfStmt[e.from], ub = unitOfStmt[e.to];
      if (!ua || !ub || ua === ub) continue;  // same unit: hidden inside
      const carried = e.kind === "carried" ||
                      (nodeById[e.from]?.op === "scf.yield") ||
                      (nodeById[e.to]?.op === "scf.yield");
      let x1, y1, x2, y2;
      if (ua.kind === "stmt" && ub.kind === "stmt" &&
          !ua.openInst && !ub.openInst) {
        // both direct statements of the current container
        const a = pos[e.from], b = pos[e.to];
        if (!a || !b) continue;
        x1 = a.x + (a.w || KW); y1 = a.y + (a.h || KH) / 2;
        x2 = b.x; y2 = b.y + (b.h || KH) / 2;
      } else {
        // aggregated edge between unit boxes
        const A = unitPos[ua], B = unitPos[ub];
        if (!A || !B) continue;
        const key = "u:" + units.indexOf(ua) + ">" + units.indexOf(ub);
        if (drawn.has(key)) continue;
        drawn.add(key);
        x1 = A.x + A.w; y1 = A.y + A.h / 2;
        x2 = B.x; y2 = B.y + B.h / 2;
      }
      let d;
      if (x2 > x1) {
        const mx = (x1 + x2) / 2;
        d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
      } else {
        const dy = Math.max(y1, y2) + 60;
        d = `M${x1},${y1} C${x1 + 30},${dy} ${x2 - 30},${dy} ${x2},${y2}`;
      }
      el("path", { d, class: carried ? "edge carried" : "edge data",
        "marker-end": carried ? "url(#arrow-carried)" : "url(#arrow)" },
        edgeLayer);
    }
    this.viewport.insertBefore(boxLayer, edgeLayer);
    this.fit();
    const visibleStmts = units.filter(u => u.kind === "stmt").length;
    return { nodeCount: nodes.length, edgeCount: edges.length,
      folded: fold ? kg.nodes.length - nodes.length : 0,
      rendered: visibleStmts,
      foreachGroups: Object.keys(foreachGroups).length,
      levelUnits: units.length, visibleStmts,
      pathDepth: this._kernelPath.length };
  }
}
