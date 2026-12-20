/* The original file is always the baseline. A saved variant has its own source coordinates. */
"use strict";
const workspace = (() => {
  let variant = null, info = null, page = "", workload = null, byId = new Map();
  let dispatchRequest = 0, selectionTimer, refreshTimer, generationRequest, pendingSelection;
  let tokens = 4, config = {}, lastSite = null, focusedLine = 0;
  let dispatchTerm = "", dispatchFilter = "", drafts = new Map();
  const esc = value => escapeHtml(value);
  const get = (route, args) => getJSON("/api/" + route + "?" + new URLSearchParams({file:state.file,...args}));
  const error = e => setStatus(e.message, true);
  const action = (label, fn, cls="btn small") => {
    const b = document.createElement("button");
    b.className = cls;
    b.textContent = label;
    b.onclick = fn;
    return b;
  };
  const labels = {K:"Input width", R:"Rows per group", TG:"Tokens per group", M:"Tile rows",
    dot4i:"Integer dot steps", lanes:"Lanes", waves32:"32-lane waves", MV_CHUNK:"Token chunk",
    MV_BFLY_PERM:"Permute lanes", GEMM_N_FASTEST:"N first", GEMM_SKIP_PADDING:"Skip padding",
    GDN_CONV_UNROLL:"Unroll factor", GDN_ROW_LANES:"Row lanes", GDN_COLS:"Columns", FLASH2_SPLIT:"Split dimensions"};
  const facts = fields => Object.entries(fields).map(([k,v]) =>
    '<span class="k">'+esc(labels[k] || k)+'</span><span>'+esc(v)+'</span>').join("");
  const diff = text => text.split("\n").map(line => '<span class="' +
    (line.startsWith("+") ? "pass" : line.startsWith("-") ? "fail" : "")+'">'+esc(line)+'</span>').join("\n");

  function resetCommand() {
    dispatchRequest++;
    clearTimeout(refreshTimer);
    workload = null;
    byId.clear();
    dispatchTerm = dispatchFilter = "";
    $("counts").textContent = "";
    page = "";
  }
  function reset(navigating=false) {
    resetCommand();
    if (!navigating) { config = {}; lastSite = null; }
    variant = info = null;
  }
  function publish() {
    clearTimeout(selectionTimer);
    selectionTimer = setTimeout(() => {
      if (!state.summary || !["127.0.0.1","localhost","[::1]"].includes(location.hostname)) return;
      const selection = currentSelection();
      if (focusedLine && !variant && state.kernel)
        selection.sourceRange = [Math.max(1,focusedLine-3),focusedLine+5];
      pendingSelection = (pendingSelection || Promise.resolve()).then(
        () => postJSON("/api/selection", selection)).catch(error);
    }, 90);
  }

  function matrix(target, family) {
    const metadata = state.summary.kernelMetadata;
    if (!metadata || !family.kernels.length) return;
    const entries = family.kernels.map(name => ({name,...metadata[name]}));
    const mv = entries.every(e => e.kind === "mv");
    const mm = entries.every(e => e.kind === "gemm");
    if (!mv && !mm) return;
    const wrap = document.createElement("div");
    wrap.className = "matrix";
    const rows = mv ? Array.from(new Set(entries.map(e=>e.parameters.R))).sort((a,b)=>a-b) : [0];
    const column = mv ? "TG" : "M";
    const cols = Array.from(new Set(entries.map(e=>e.parameters[column]))).sort((a,b)=>a-b);
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th>"+(mv?"Rows ↓ · Tokens →":"Tile rows →")+"</th>"+
      cols.map(c=>"<th>"+c+"</th>").join("")+"</tr></thead>";
    for (const r of rows) {
      const row = table.insertRow();
      row.insertCell().textContent = mv ? r : entries[0].parameters.mode;
      for (const c of cols) {
        const cell = row.insertCell();
        const match = entries.find(e=>(!mv || e.parameters.R === r) && e.parameters[column] === c);
        const b = action(match ? "Open" : "+", async () => {
          const name = match?.name || entries[0].name;
          if (state.kernel !== name || variant) await openKernel(name);
          if (!match && state.kernel === name) edit({R:r, TG:c});
        }, match?.name === state.kernel ? "chosen" : match ? "present" : "empty-cell");
        b.title = match?.name || "Preview a new specialization from " + entries[0].name;
        b.setAttribute("aria-label", b.title + (mv ? " · R"+r+" TG"+c : " · M"+c));
        cell.append(b);
        if (match?.measurement) {
          const m=match.measurement;
          const link=action(m.speedup.toFixed(3)+"×",async()=>{
            try {
              const item=await get("variant",{id:m.variant});
              await openKernel(match.name,"switch",item);
              if (item.id===variant?.id) edit();
            } catch(e) {error(e);}
          },"ref");
          link.title="Last measured variant · "+m.command+" · "+m.tokens+" tokens · "+m.device;
          cell.append(link);
        }
      }
    }
    wrap.append(table);
    target.append(wrap);
  }

  function visibility() {
    const kernel = state.view === "kernel";
    $("stageBar").hidden = !kernel;
    $("workloadBar").hidden = !state.command || kernel || state.view === "summary";
    $("workPage").hidden = !page;
    if (!page) $("workPage").replaceChildren();
    $("editVariant").disabled=kernel && (state.kernelGraph.defKind !== "kernel" || state.kernelGraph.line===state.kernelGraph.endLine);
    $("kernelSweep").hidden=$("editVariant").disabled;
    for (const id of ["kernelCrumb","kernelClosure"]) if ($(id)) $(id).hidden = !kernel || !!page;
    $("foldToggle").hidden = $("factorToggle").hidden = !kernel || !!page;
    if (kernel || !$("workloadBar").hidden)
      $("canvasTools").hidden = !!page || !$("sourcePage").hidden;
    for (const b of $("stageBar").children) if (b.id)
      b.setAttribute("aria-pressed", String(b.id === (page || "structure")));
    $("dispatchView").textContent = page === "dispatch" ? "Graph" : "Dispatch";
  }
  function sync() {
    if (state.view !== "kernel") {
      variant = info = null;
      focusedLine = 0;
      if (page !== "dispatch" || !state.command) page = "";
    }
    visibility();
    if (!$("workloadBar").hidden) {
      if (!workload) evaluate();
      else paintDispatch();
    }
    publish();
  }
  function back() {
    if (page) {
      page = "";
      visibility();
      return true;
    }
    if (variant) {
      openKernel(state.kernel);
      return true;
    }
    return false;
  }
  function enterKernel(kg, candidate) {
    variant = candidate;
    page = "";
    info = null;
    focusedLine = 0;
    view._kernelName = null;
    generationRequest = kg.defKind === "kernel" && kg.endLine > kg.line
      ? get("generation", {name:kg.kernel,root:state.pkg}).then(data => {
          if (state.kernelGraph === kg) info = data;
          return data;
        }).catch(e => { if (state.kernelGraph === kg) error(e); return null; })
      : Promise.resolve(null);
  }
  function linkOrigin(origin, revision) {
    const href = "https://github.com/loom-fun/loom-skills/blob/"+encodeURIComponent(revision)+
      "/skills/loom-port-llm/starter/"+encodeURIComponent(origin.file)+"#L"+origin.line;
    return '<a target="_blank" rel="noopener noreferrer" href="'+href+'">'+
      esc(origin.file+" · "+origin.function+"()")+'</a>';
  }
  function showOrigin(line) {
    focusedLine = line;
    const mapped = variant ? variant.provenance : info;
    if (!mapped || (variant ? mapped.emittedSHA256 !== variant.sourceHash : mapped.status !== "verified")) return;
    const relative = line - state.kernelGraph.line + 1;
    for (const origin of mapped.origins || []) {
      const region = origin.regions?.find(r=>r.start <= relative && r.end >= relative);
      if (region) {
        $("inspector").insertAdjacentHTML("afterbegin", '<div class="origin">'+linkOrigin(origin,mapped.revision)+
          (region.slot != null ? " · token slot "+region.slot : "")+'</div>');
      }
    }
  }
  async function describeKernel(kg) {
    if (kg.defKind !== "kernel") return;
    const box = document.createElement("section");
    box.className = "generation";
    box.textContent = kg.line === kg.endLine ? "Declaration only" : "Checking generator…";
    $("inspector").prepend(box);
    const data = await generationRequest;
    if (!data || !box.isConnected) return;
    const params = variant ? variant.parameters : data.parameters;
    const status = variant ? "Experiment" : data.status;
    box.innerHTML = '<div class="row"><span class="origin '+esc(status)+'">'+esc(status)+'</span>'+
      '<span class="count">'+data.sites.length+' launch sites</span></div>'+
      '<h2>'+esc(variant?.label || data.family)+'</h2><p class="muted small">'+
      esc(variant ? "Saved separately from the program. Lines refer to this variant." : data.message)+'</p>'+
      '<div class="kv">'+facts(params)+'</div><div class="row tools"></div>';
    const actions = box.querySelector(".tools");
    actions.append(action("Edit variants",()=>edit(),"btn primary small"));
    if (variant) actions.append(action("Original",()=>openKernel(data.name)));
    if (data.diff) actions.append(action("Generator diff",()=>showModal("Generated → installed",data.diff)));
    const family = state.summary.kernelFamilies.find(f=>f.family===data.family);
    if (family && family.count > 1) {
      const details = document.createElement("details");
      details.innerHTML = '<summary>Family · '+family.count+' kernels</summary>';
      matrix(details, family);
      for (const name of family.kernels) details.append(listButton("kernel",name,()=>openKernel(name)));
      box.append(details);
    }
    if (data.base) box.append(action("Base · "+data.base,()=>openKernel(data.base)));
    for (const name of data.derived) box.append(action("Derived · "+name,()=>openKernel(name)));
    if (data.origins.length) {
      const details = document.createElement("details");
      details.innerHTML = '<summary>Generator · '+esc(data.revision.slice(0,8))+'</summary>';
      const mapped = variant?.provenance || data;
      for (const o of mapped.origins || []) {
        const line = document.createElement("div");
        line.innerHTML = linkOrigin(o,data.revision);
        if (variant ? variant.sourceHash === mapped.emittedSHA256 : data.status === "verified")
          for (const r of o.regions || []) {
            const start = kg.line+r.start-1;
            line.append(action("L"+start,()=>{focusedLine=start; showSource(start,kg.line+r.end-1,start);},"ref"));
          }
        details.append(line);
      }
      box.append(details);
    }
    if (data.sites.length) {
      const sites = document.createElement("details");
      sites.innerHTML = '<summary>Launch sites · '+data.sites.length+'</summary>';
      let cursor=0;
      const more = action("Show more",fill);
      function fill() {
        for (const site of data.sites.slice(cursor,cursor+25))
          sites.append(action((site.file && site.file!==state.file ? site.rel.split("/").pop()+" · " : "")+
            site.command+" · L"+site.line,e=>goToSite(site,e.shiftKey),"site-link"));
        cursor+=25;
        if (cursor < data.sites.length) sites.append(more);
        else more.remove();
      }
      fill();
      box.append(sites);
    }
    if (data.variants.length) box.append(action(data.variants.length+" saved · See history",()=>edit()));
  }

  function rememberSite(n) {
    lastSite={file:state.file,command:state.command,id:n.id};
  }
  function preferredSite(sites) {
    if (!lastSite) return;
    return sites.find(s=>s.id===lastSite.id && s.command===lastSite.command &&
      (s.file || state.file)===lastSite.file);
  }
  async function goToSite(site, select=false) {
    const command = site.command || state.command;
    if (site.file && site.file!==state.file) {
      // Reuse the caller's selection when returning from an imported kernel.
      const previous=fileTrail.at(-1);
      if (previous?.file===site.file && previous.caller.command===command) {
        await backToCaller();
        if (state.file!==site.file || state.command!==command) return;
      } else if (!await loadFile(site.file)) return;
    }
    if (state.command !== command || !state.graph) await openCommand(command);
    if (state.command !== command || (site.file && state.file!==site.file)) return;
    page = "";
    const n = state.graph.nodes.find(n=>n.id===site.id);
    const cluster = state.graph.clusters.find(c=>c.nodeIds.includes(site.id));
    if (n && cluster) {
      expandCluster(cluster.id);
      if (select) {
        toggleBenchmark(n);
        activateTab("bench");
        panel("Right",true);
      } else inspectNode(n);
      const el = $("graph").querySelector('[data-node="'+site.id+'"]');
      if (el) view.reveal(el);
    }
  }
  function guard(id) {
    const site = byId.get(id);
    $("why")?.remove();
    if (!site) return;
    const section = document.createElement("div");
    section.id = "why";
    section.innerHTML = '<span class="origin '+site.state+'">'+site.state+' · '+tokens+' tokens</span>';
    for (const test of site.conditions) {
      const label = (test.value == null ? "? " : test.value===test.expected ? "✓ " : "× ")+
        (test.expected ? "" : "not ")+test.expression;
      const b = action(label,()=>showSource(test.line,test.line,test.line),"site-link");
      b.disabled = !test.line;
      b.title = test.line ? "Condition at L"+test.line : "Runtime region";
      section.append(b);
    }
    if (!site.conditions.length) section.append(" Unconditional");
    $("inspector").prepend(section);
  }
  function paintDispatch() {
    if (!workload) return;
    for (const el of $("graph").querySelectorAll("[data-node]"))
      el.dataset.dispatch = byId.get(el.dataset.node)?.state || "";
    const counts = workload.counts;
    $("counts").textContent = number(counts.active)+" active · "+number(counts.inactive)+" skipped · "+counts.unknown+" unknown";
    if (state.view==="nodes" && state.inspected) guard(state.inspected.id);
    if (page === "dispatch") dispatchPage();
  }
  async function evaluate() {
    if (!state.command || state.view==="kernel") return;
    const id = ++dispatchRequest;
    $("counts").textContent = "Reading branches…";
    try {
      const d = await get("dispatch", {command:state.command,tokens,config:JSON.stringify(config)});
      if (id !== dispatchRequest) return;
      workload = d;
      byId = new Map(d.sites.map(s=>[s.id,s]));
      if (state.view !== "kernel") paintDispatch();
      publish();
    } catch(e) { if (id===dispatchRequest) { $("counts").textContent = e.message; error(e); } }
  }
  function dispatchPage() {
    page = "dispatch";
    visibility();
    const box = $("workPage");
    box.innerHTML = '<div class="row"><h2>Launch decisions</h2><span class="count">'+esc(state.command)+'</span></div>'+
      '<p class="muted small">Static prediction for this command. Unknown branches need more inputs or runtime data.</p>'+
      '<div class="row"><input id="dispatchQuery" class="filter" type="search" placeholder="Kernel, argument or line…" aria-label="Filter launches">'+
      '<select id="branchFilter" aria-label="Filter branch state"><option value="">All branches</option><option>active</option><option>inactive</option><option>unknown</option></select><span id="matches" class="count"></span></div>'+
      '<div id="dispatchInputs" class="row"></div><div id="sites"></div>';
    if (!workload) return;
    for (const key of workload.keys.filter(k=>k && k!=="llm.tokens")) {
      const label = document.createElement("label");
      label.textContent = key+" ";
      const input = document.createElement("input");
      input.type="number"; input.min="0"; input.placeholder="?";
      input.value=config[key]??"";
      input.onchange=()=>{
        if (!input.reportValidity()) return;
        if (!input.value) delete config[key];
        else config[key]=input.valueAsNumber;
        evaluate();
      };
      label.append(input);
      $("dispatchInputs").append(label);
    }
    const query = $("dispatchQuery"), filter = $("branchFilter");
    query.value=dispatchTerm;
    filter.value=dispatchFilter;
    const launches=new Map(state.graph.nodes.filter(n=>n.kind==="launch").map(n=>[n.id,n]));
    function list() {
      dispatchTerm=query.value; dispatchFilter=filter.value;
      const term=dispatchTerm.toLowerCase();
      const sites=workload.sites.filter(s=>(!dispatchFilter||s.state===dispatchFilter) &&
        (s.kernel+" L"+s.line+" "+s.args.join(" ")).toLowerCase().includes(term));
      $("matches").textContent=number(sites.length)+" launches";
      const table=$("sites");
      table.replaceChildren();
      let offset=0;
      const more=action("Show 80 more",render);
      function render() {
        for (const s of sites.slice(offset,offset+80)) {
          const row=document.createElement("div");
          row.className="decision";
          row.innerHTML='<span class="origin '+s.state+'">'+s.state+'</span>'+
            '<button class="launch-name">'+esc(s.kernel)+'</button><button class="ref">L'+s.line+'</button>'+
            '<div class="reasons">'+(s.conditions.map(t=>'<span class="'+(t.value==null?"uncertain":t.value===t.expected?"pass":"fail")+'">'+
            (t.value==null?"? ":t.value===t.expected?"✓ ":"× ")+(t.expected?"":"not ")+esc(t.expression)+'</span>').join("")||"Unconditional")+'</div>';
          const launch=launches.get(s.id);
          if (launch) {
            row.dataset.launch=s.id;
            const check=document.createElement("input");
            check.type="checkbox";
            check.checked=state.selected.has(s.id);
            check.setAttribute("aria-label","Benchmark "+s.kernel+" at line "+s.line);
            check.onchange=()=>toggleBenchmark(launch);
            row.querySelector(".origin").before(check);
            row.addEventListener("click",e=>{
              if (!e.shiftKey || e.target===check) return;
              e.preventDefault();
              e.stopPropagation();
              toggleBenchmark(launch);
            },true);
          }
          row.querySelector(".launch-name").title=s.args.join(", ");
          row.querySelector(".launch-name").onclick=()=>{
            if (launch) rememberSite(launch);
            if (state.summary.kernelMetadata[s.kernel] || state.summary.links?.["kernel:"+s.kernel]) openKernel(s.kernel);
            else goToSite(s);
          };
          row.querySelector(".ref").onclick=()=>goToSite(s);
          table.append(row);
        }
        offset+=80;
        if (offset<sites.length) table.append(more);
        else more.remove();
      }
      render();
    }
    query.oninput=filter.onchange=list;
    list();
  }

  function codeRows(box, nodes) {
    for (const n of nodes) {
      const row = action("",()=>inspectKernelNode(n),"ir-line sv-line");
      row.innerHTML='<span class="line-no">'+n.line+'</span><span>'+sourceLine(n.text)+'</span>';
      row.dataset.line=n.line;
      box.append(row);
    }
  }
  function showStage(id) {
    const group=$("stage-"+id);
    group?.scrollIntoView({block:"center"});
    group?.querySelector("summary").focus({preventScroll:true});
  }
  function algorithm(raw=false) {
    const kg = state.kernelGraph;
    page = raw ? "rawIR" : "algorithm";
    visibility();
    const box=$("workPage");
    box.innerHTML='<h2>'+esc(variant?.label || kg.kernel)+'</h2>';
    const selected = state.inspected?.line || focusedLine;
    if (raw) {
      const lines=document.createElement("div");
      lines.className="ir-list";
      const code=variant?.source || info?.source;
      if (code) {
        const indexed=new Map(kg.nodes.map(n=>[n.line,n]));
        code.trimEnd().split("\n").forEach((text,i)=>{
          const line=kg.line+i, n=indexed.get(line);
          const row=action("",()=>n ? inspectKernelNode(n) : showSource(line,line,line),"ir-line sv-line");
          row.dataset.line=line;
          row.innerHTML='<span class="line-no">'+line+'</span><span>'+sourceLine(text)+'</span>';
          lines.append(row);
        });
      } else codeRows(lines,kg.nodes.slice().sort((a,b)=>a.line-b.line));
      box.append(lines);
      const current=box.querySelector('[data-line="'+selected+'"]');
      current?.classList.add("current");
      current?.scrollIntoView({block:"center"});
      return;
    }
    const nodes=new Map(kg.nodes.map(n=>[n.id,n]));
    box.insertAdjacentHTML("beforeend",'<p class="muted small">Stages follow source order. Numbered links trace SSA inputs. Expand a stage to inspect its instructions.</p>');
    for (const g of kg.groups) {
      const stage=document.createElement("details");
      stage.id="stage-"+g.id;
      stage.className="stage";
      const highlight=Object.entries(g.ops).sort((a,b)=>b[1]-a[1]);
      if (g.ops["vector.dot4i"]) highlight.sort(([a],[b])=>Number(b==="vector.dot4i")-Number(a==="vector.dot4i"));
      const tags=(g.repetitions ? g.repetitions.length+" copies · " : "")+highlight.slice(0,3).map(([op,n])=>esc(op)+(n>1?" × "+n:"")).join(" · ");
      stage.innerHTML='<summary><span class="order">'+(g.id+1)+'</span><span><b>'+esc(g.label)+
        '</b><small>'+tags+'</small></span><span class="count">'+g.ids.length+' ops</span></summary>';
      const inputs=document.createElement("div");
      inputs.className="inputs";
      inputs.append(action("L"+g.line+"–"+g.endLine,()=>{
        panel("Right",true); activateTab("inspector");
        focusedLine=g.line;
        showSource(g.line,g.endLine,g.line);
      },"ref"));
      if (g.inputs.length) inputs.append(" ← ");
      for (const idx of g.inputs) {
        const b=action(String(idx+1),()=>showStage(idx),"ref");
        b.title=kg.groups[idx].label;
        inputs.append(b);
      }
      const sub=document.createElement("div");
      sub.className="ir-list";
      stage.append(sub);
      const wrap=document.createElement("div");
      wrap.className="step";
      wrap.append(stage,inputs);
      box.append(wrap);
      stage.ontoggle=()=>{
        if (!stage.open || sub.childElementCount) return;
        const mapped=variant?.provenance || info;
        const verified=variant ? variant.sourceHash===mapped?.emittedSHA256 : info?.status==="verified";
        const regions=verified && mapped?.origins?.find(o=>o.function==="iq_dot")?.regions;
        const parts=g.repetitions || (regions && regions.filter(r=>r.start+kg.line-1>=g.line && r.end+kg.line-1<=g.endLine));
        const members=g.ids.map(id=>nodes.get(id));
        if (parts?.length && (g.repetitions || g.ops["vector.dot4i"])) {
          let cursor=0;
          for (const part of parts) {
            const offset=g.repetitions ? 0 : kg.line-1;
            const start=part.start+offset, end=part.end+offset;
            const section=document.createElement("details");
            const operations=members.filter(n=>n.line>=start && n.line<=end);
            codeRows(sub,members.filter(n=>n.line>=cursor && n.line<start));
            section.innerHTML=g.repetitions ? '<summary>Copy '+(part.slot+1)+' · L'+start+'–'+end+'</summary>' :
              '<summary>Token slot '+part.slot+' · weight '+part.weight+' · '+
              operations.filter(n=>n.op==="vector.dot4i").length+' dot steps</summary>';
            codeRows(section,operations);
            sub.append(section);
            cursor=end+1;
          }
          codeRows(sub,members.filter(n=>n.line>=cursor));
        } else codeRows(sub,members);
      };
      if (selected>=g.line && selected<=g.endLine) {
        stage.open=true;
        requestAnimationFrame(()=>showStage(g.id));
      }
    }
  }

  function resultCard(row) {
    const card=document.createElement("section");
    card.className="measurement";
    card.innerHTML='<div class="row"><span class="origin '+row.status+'">'+esc(row.status)+'</span>'+
      '<span class="small">'+esc(row.command)+' · '+row.tokens+' tokens · '+esc(row.device)+'</span></div>';
    if (row.error) {
      const msg=document.createElement("pre");
      msg.className="fail"; msg.textContent=row.error;
      card.append(msg);
    }
    if (row.status==="verified") {
      const max=Math.max(row.baseline.meanMs,row.candidate.meanMs);
      for (const [label, sample] of [["Baseline",row.baseline],["Variant",row.candidate]]) {
        const bar=document.createElement("div");
        bar.className="bar-row";
        bar.innerHTML='<span>'+label+'</span><span><i style="width:'+100*sample.meanMs/max+
          '%"></i></span><b>'+sample.meanMs.toFixed(5)+' ms</b>';
        bar.title=sample.iterations+" iterations · p50 "+sample.p50Ms+" ms";
        card.append(bar);
      }
      card.insertAdjacentHTML("beforeend",'<div class="small">Mean time · '+row.speedup.toFixed(3)+'× baseline speed · outputs matched</div>');
    }
    const detail=document.createElement("details");
    detail.innerHTML='<summary>Inputs and suite IDs</summary><pre>'+esc(JSON.stringify({
      linked:row.linked,outputs:row.outputs,seed:row.seed,baseline:row.baseline,candidate:row.candidate,args:row.argInfo
    },null,2))+'</pre>';
    card.append(detail);
    return card;
  }

  function comparisons(box,data) {
    const records=data.comparisons.filter(r=>r.variant===variant.id);
    const block=document.createElement("div");
    box.append(block);
    block.innerHTML='<h3>Compare with original</h3>';
    if (variant.fileHash!==data.fileHash) {
      block.append("The program changed. This experiment is read-only.");
    } else if (data.sites.length) {
      const form=document.createElement("div");
      form.innerHTML='<div class="row"><select id="callSite" aria-label="Launch site"></select>'+
        '<label>Tokens <input type="number" min="1" max="8192" id="pairTokens" required></label></div>'+
        '<details><summary>Scalar and buffer overrides</summary>'+
        '<p class="small muted">JSON objects keyed by kernel.argument. Enter buffer sizes in bytes.</p>'+
        '<label>Scalars<textarea id="scalarArgs" rows="2">{}</textarea></label>'+
        '<label>Buffers<textarea id="bufferArgs" rows="2">{}</textarea></label></details>'+
        '<p class="small muted">One launch with seeded synthetic inputs. Run captures the original output, checks both kernels, then times both. Use an exclusive GPU slot.</p>'+
        '<div class="row"><button id="preparePair" class="btn small">Prepare pair</button>'+
        '<button id="runPair" class="btn small">Run on GPU</button></div><div class="feedback" role="status"></div>';
      block.append(form);
      const picker=$("callSite");
      data.sites.forEach((s,i)=>picker.append(new Option(
        (s.file && s.file!==state.file ? s.rel.split("/").pop()+" · " : "")+
        s.command+" · L"+s.line+" · "+s.args.join(", "),String(i))));
      const clicked=preferredSite(data.sites)
        || data.sites.find(s=>s.command===state.command && byId.get(s.id)?.state==="active");
      if (clicked) picker.value=String(data.sites.indexOf(clicked));
      $("pairTokens").value=clicked ? tokens : (data.parameters.TG || data.parameters.M || tokens);
      const prepare=$("preparePair"), run=$("runPair"), feedback=form.querySelector(".feedback");
      const compare=async execute=>{
        if (!$("pairTokens").reportValidity()) return;
        prepare.disabled=run.disabled=true;
        feedback.textContent=execute ? "Verifying outputs and measuring both suites…" : "Preparing both modules…";
        try {
          const site=data.sites[picker.selectedIndex];
          const body={root:state.pkg,file:state.file,caller:site.file,variant:variant.id,command:site.command,nodeIds:[site.id],
            tokens:$("pairTokens").valueAsNumber,params:JSON.parse($("scalarArgs").value),
            bufferBytes:JSON.parse($("bufferArgs").value),run:execute};
          const res=await fetch("/api/variant/compare",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
          const result=await res.json();
          if (!res.ok) throw new Error(result.error||"Comparison failed");
          data.comparisons.unshift(result);
          if (result.status==="verified" && body.file===state.file)
            state.summary.kernelMetadata[data.name].measurement=result;
          form.after(resultCard(result));
          feedback.textContent="";
        } catch(e) { feedback.textContent=e.message; }
        finally {prepare.disabled=run.disabled=false;}
      };
      prepare.onclick=()=>compare(false);
      run.onclick=()=>compare(true);
    } else block.append("No launch site in this file. Download the source for a standalone test.");
    for (const record of records) block.append(resultCard(record));
  }

  function download(name, text) {
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([text],{type:"text/plain"}));
    link.download=name;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  async function edit(presetValues={}) {
    const kg=state.kernelGraph;
    if (!kg) return;
    page="editVariant";
    visibility();
    const box=$("workPage");
    box.textContent="Reading generation history…";
    const data=await generationRequest;
    if (page!=="editVariant" || state.kernelGraph!==kg) return;
    if (!data) { box.textContent="No kernel definition available for editing."; return; }
    box.scrollTop=0;
    const stale=variant && variant.fileHash!==data.fileHash;
    const key=state.file+"#"+data.hash+"#"+(variant?.id || "");
    const draft=drafts.get(key);
    const settings={...(variant?.settings || data.settings),...draft?.settings,...presetValues};
    box.innerHTML='<div class="row"><h2>'+esc(data.name)+'</h2><span class="origin '+data.status+'">Original · '+esc(data.status)+'</span></div>'+
      '<p class="muted small">'+esc(data.message.replace(/\.?$/, "."))+' The original program stays unchanged.</p>'+
      '<div class="row"><label>Working from <select id="history"></select></label><button class="btn small" id="exportKernel">Download kernel</button></div>'+
      '<div id="baselineDiff"></div><div id="comparison"></div>'+
      '<section id="draft"><h3>New variant</h3><div class="row"><select id="method" aria-label="Edit method"></select>'+
      '<select id="scope" aria-label="Scope"><option value="single">This kernel only</option></select></div>'+
      '<div id="options"></div><textarea id="codeEdit" spellcheck="false" wrap="off" aria-label="Edit kernel source"></textarea>'+
      '<div id="editHint" class="muted small"></div><div class="row"><input id="variantLabel" class="filter" placeholder="Variant name" maxlength="100" aria-label="Variant name">'+
      '<button class="btn small" id="previewEdit">Preview diff</button><button class="btn small primary" id="saveEdit" disabled>Save variant</button></div>'+
      '<div class="feedback" role="status" id="editStatus"></div><div id="editDiff"></div></section>';
    const history=$("history");
    history.append(new Option("Original",""));
    for (const v of data.variants) history.append(new Option(v.label+" · "+v.id.slice(0,6)+(v.stale?" · stale":""),v.id));
    history.value=variant?.id || "";
    $("exportKernel").after(action("Refresh history",async()=>{
      try {
        const updated=await get("generation",{name:data.name,root:state.pkg});
        if (!history.isConnected) return;
        if (updated.fileHash!==data.fileHash) throw new Error("Program changed. Reopen this file.");
        generationRequest=Promise.resolve(updated);
        info=updated;
        edit();
      } catch(e) {error(e);}
    }));
    history.onchange=async()=>{
      try {
        const choice=history.value;
        const selected=choice ? await get("variant",{id:choice}) : null;
        if (!history.isConnected || history.value!==choice) return;
        await openKernel(data.name,"switch",selected);
        if (state.kernel===data.name && variant?.id===selected?.id) edit();
      } catch(e){error(e);}
    };
    $("exportKernel").onclick=()=>download(data.name+".loom",variant?.source||data.source);
    if (data.diff) $("baselineDiff").append(action("Inspect differences from generator",()=>showModal("Generated → installed",data.diff)));
    if (variant) {
      const text=[variant.diff,...Object.values(variant.relatedDiffs)].join("\n");
      $("baselineDiff").append(action("Saved diff",()=>showModal("Original → saved variant",text)));
      if (!stale) $("baselineDiff").append(action("Download program",async()=>{
        try {
          const file=state.file, id=variant.id;
          const response=await fetch("/api/variant/export?"+new URLSearchParams({file,id}));
          if (!response.ok) throw new Error((await response.json()).error);
          download(file.split("/").pop().replace(/\.loom$/,"")+"-"+id.slice(0,8)+".loom",await response.text());
        } catch(e) {error(e);}
      }));
      $("baselineDiff").append(action("Source map",()=>showModal("Variant provenance",JSON.stringify({
        settings:variant.settings, provenance:variant.provenance,original:variant.hash,source:variant.sourceHash,
        parent:variant.parent,affected:variant.affected},null,2))));
      for (const [name,source] of Object.entries(variant.related))
        $("baselineDiff").append(action("Download "+name,()=>download(name+".loom",source)));
      comparisons($("comparison"),data);
    }
    if (stale) { $("draft").hidden=true; return; }
    const method=$("method"), scope=$("scope"), source=$("codeEdit"), label=$("variantLabel");
    const save=$("saveEdit"), check=$("previewEdit"), status=$("editStatus"), changes=$("editDiff");
    if (data.canGenerate) method.append(new Option("Generator settings","generate"));
    method.append(new Option("Edit Loom source","source"));
    if (data.canGenerate && (data.diff || variant))
      method.append(new Option("Start from clean generator","clean"));
    if (data.derived.length) scope.append(new Option("Base and live-row copy","base"));
    if (data.base) scope.append(new Option("Shared live-row guard","transformation"));
    if (draft && !Object.keys(presetValues).length) {method.value=draft.method; scope.value=draft.scope;}
    label.value=draft?.label || "";
    source.value=draft?.source ?? variant?.source ?? data.source;
    const options=$("options");
    for (const [k,values] of Object.entries(data.options)) {
      const l=document.createElement("label");
      l.textContent=labels[k] || k;
      l.title=k;
      const select=document.createElement("select");
      select.dataset.option=k;
      for (const v of values) select.append(new Option(v,v));
      select.value=settings[k];
      l.append(select); options.append(l);
    }
    const values=()=>Object.fromEntries([...options.querySelectorAll("select")].map(s=>[s.dataset.option,Number(s.value)]));
    let checked=null, serial=0;
    function invalidate() {
      serial++; checked=null; save.disabled=true;
      check.disabled=false;
      changes.replaceChildren();
      status.textContent="";
      if (scope.value==="transformation") method.value="source";
      method.disabled=scope.value==="transformation";
      source.hidden=method.value!=="source";
      options.hidden=!source.hidden;
      $("editHint").textContent=scope.value==="transformation" ?
        "Edit the %lv_dead and %lv_live guard. Preview lists every compatible copy." :
        method.value==="clean" ? "This separate experiment omits local edits. Review the diff before saving." :
        source.hidden ? "Matching local edits carry over. Overlapping changes stop generation." :
        "Keep the original symbol and arguments. Preview checks structure. Verify output before using the variant.";
      drafts.set(key,{method:method.value,scope:scope.value,source:source.value,settings:values(),label:label.value});
    }
    $("draft").oninput=invalidate;
    invalidate();
    async function submit(saving) {
      const seq=++serial;
      const body={file:state.file, name:data.name, hash:data.hash,fileHash:data.fileHash,scope:scope.value,
        label:label.value.trim() || (source.hidden ? Object.entries(values()).map(([k,v])=>k+"="+v).join(" · ") : "Source edit"),
        cleanGeneration:method.value==="clean", parent:variant?.id,...(source.hidden ? {settings:values()} : {source:source.value})};
      if (saving) body.sourceHash=checked.sourceHash;
      save.disabled=check.disabled=true;
      status.textContent=saving?"Saving…":"Building preview…";
      try {
        const result=await postJSON("/api/variant/"+(saving?"save":"preview"),body);
        if (seq!==serial || !status.isConnected) return;
        if (saving) {
          drafts.delete(key);
          await openKernel(data.name,"switch",result);
          if (variant?.id===result.id) {
            await edit();
            setStatus("Variant saved · "+result.label);
          }
          return;
        }
        checked=result;
        const output=[result.diff,...Object.values(result.relatedDiffs)].join("\n");
        status.textContent=result.parentDiff ? "Review changes to "+result.affected.join(", ") :
          "No change from the selected version.";
        changes.innerHTML='<div class="kv">'+facts(result.parameters)+'</div><pre>'+diff(output)+'</pre>';
        if (variant && result.parentDiff)
          changes.prepend(action("Compare with parent",()=>showModal("Parent → candidate",result.parentDiff)));
        if (output) changes.prepend(action("Inspect candidate source",()=>showModal("Candidate",result.source)));
        save.disabled=!result.parentDiff;
      } catch(e) { if (seq===serial) status.textContent=e.message; }
      finally {if (seq===serial) check.disabled=false;}
    }
    check.onclick=()=>submit(false);
    save.onclick=()=>submit(true);
    if (Object.keys(presetValues).length) submit(false);
  }

  function bind() {
    $("mcpSetup").ontoggle=async()=>{
      if (!$("mcpSetup").open) return;
      try {
        const mcp=await getJSON("/api/mcp");
        $("mcpInfo").textContent=mcp.url ? mcp.url+" · "+mcp.access+
          ". Use the bearer token file shown at startup." : "Use stdio to connect to this Studio instance.";
        $("copyMcp").onclick=()=>showModal("MCP client configuration",JSON.stringify({
          mcpServers:{"loom-studio":{command:mcp.stdio[0],args:mcp.stdio.slice(1)}}},null,2));
      } catch(e) {$("mcpInfo").textContent=e.message; $("copyMcp").hidden=true;}
    };
    $("inspectContext").onclick=async()=>{
      try {
        showModal("Selection context",JSON.stringify(await postJSON("/api/assistant/context",currentSelection()),null,2));
      } catch(e) {error(e);}
    };
    $("algorithm").onclick=async()=>{
      const kg=state.kernelGraph;
      await generationRequest;
      if (kg===state.kernelGraph) algorithm();
    };
    $("rawIR").onclick=async()=>{
      const kg=state.kernelGraph;
      await generationRequest;
      if (kg===state.kernelGraph) algorithm(true);
    };
    $("structure").onclick=()=>{page=""; visibility();};
    $("editVariant").onclick=()=>edit();
    $("dispatchView").onclick=()=>page==="dispatch" ? back() : dispatchPage();
    for (const input of [$("tokens"),$("tokenRange")]) input.oninput=()=>{
      if (!input.validity.valid || !(input.valueAsNumber>=1)) return;
      tokens=input.valueAsNumber;
      resetBench();
      $("tokens").value=$("tokenRange").value=tokens;
      $("counts").textContent="Updating…";
      clearTimeout(refreshTimer);
      ++dispatchRequest;
      refreshTimer=setTimeout(evaluate,130);
    };
  }
  return {bind,reset,resetCommand,sync,back,publish,guard,showOrigin,enterKernel,describeKernel,matrix,
    rememberSite,preferredSite,get kernelInfo(){return generationRequest;},
    dispatchState:()=>page === "dispatch" ? {term:dispatchTerm, filter:dispatchFilter} : null,
    restoreDispatch(saved) {
      dispatchTerm = saved.term;
      dispatchFilter = saved.filter;
      dispatchPage();
    },
    get variant(){return variant;},get config(){return config;},get tokens(){return tokens;}};
})();
