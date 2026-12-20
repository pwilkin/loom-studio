// The dialog owns a snapshot of the selection. A prepared plan can only run once.
(() => {
  const box = $("sweep"), view = $("sweepView"), history = $("sweepHistory");
  const fields = $("sweepFields"), axis = $("sweepAxis"), inputs = $("sweepInputs");
  const esc = escapeHtml;
  const number = n => n == null ? "—" : n.toLocaleString("en-US", {maximumFractionDigits:2});
  const us = n => n == null ? "—" : (n/1000).toFixed(3);
  const title = r => r.name+" · "+new Date(r.started*1000).toLocaleString();
  let selection, revision = 0, running = false, recent = [];

  function status(text, fail=false) {
    $("sweepStatus").classList.toggle("fail",fail);
    $("sweepStatus").textContent=text;
  }
  window.refreshSweeps = async () => {
    const file = state.file;
    if (!file) return;
    try {
      const data = await getJSON("/api/roofline?"+new URLSearchParams({file}));
      if (file !== state.file) return;
      recent=data.sweeps;
      const link=$("latestSweep");
      link.hidden=!recent.length;
      if (recent.length) link.textContent="Last sweep · "+recent[0].name;
    } catch { $("latestSweep").hidden=true; }
  };
  function reset() {
    ++revision;
    view.replaceChildren();
    status("");
    $("sweepPlan").disabled=!selection.available;
  }
  function input(kind, key, value, hint) {
    if ([...inputs.children].some(el=>el.firstElementChild.dataset.key===key &&
        el.firstElementChild.dataset.kind===kind)) return;
    const label=document.createElement("label");
    label.textContent=hint;
    label.title=key;
    const el=document.createElement("input");
    el.type="number"; el.className="filter"; el.step=kind==="params"?"any":"1";
    if (kind!=="params") el.min=kind==="config"?"0":"1";
    el.placeholder="Set value"; el.value=value??"";
    el.dataset.kind=kind; el.dataset.key=key;
    label.append(el); inputs.append(label);
    if (kind!=="bufferBytes") axis.add(new Option(key,kind+":"+key));
  }
  const target=$("sweepTarget");
  let fromEditor=false;
  async function setup() {
    const kernel=state.view==="kernel" && state.kernelGraph?.defKind==="kernel";
    const authored=!fromEditor && $("benchMode").value==="authored";
    const record=$("authoredCase").value;
    const nodes=[...state.selected];
    const choices=[];
    let preferred;
    selection={available:false,authored,tokens:workspace.tokens};
    reset();
    const rev=revision;
    const about=$("sweepAbout");
    target.replaceChildren();
    $("targetLabel").hidden=true;
    fields.hidden=true;
    $("sweepIsolate").checked=false;
    $("sweepNote").value="";
    $("axisLabel").hidden=$("valuesLabel").hidden=$("isolateLabel").hidden=authored;
    if (authored) {
      choices.push({label:record || "All benchmarks in file",base:{mode:"authored",file:state.file,
        benchmarks:record?[record]:undefined}});
    } else {
      if (!fromEditor && nodes.length && state.command) {
        const first=state.graph.nodes.find(n=>n.id===nodes[0]);
        const label=nodes.length===1 ? first.label+" · L"+first.line : nodes.length+" selected launches";
        preferred={label:label+" · "+state.command,base:{file:state.file,command:state.command,nodeIds:nodes}};
        choices.push(preferred);
      }
      if (kernel) {
        about.textContent="Finding launch sites…";
        const data=await workspace.kernelInfo;
        if (rev!==revision) return;
        const sites=data?.sites || [];
        const clicked=workspace.preferredSite(sites);
        for (const site of sites) {
          const option={label:(site.rel || state.file.split("/").pop())+" · "+site.command+" · L"+site.line,
            kernelSite:true,base:{file:site.file || state.file,command:site.command,nodeIds:[site.id]}};
          choices.push(option);
          if (!preferred && (site===clicked || sites.length===1)) preferred=option;
        }
      } else {
        const command=currentSelection().command;
        let graph=state.graph;
        if (!graph && command && state.file) {
          about.textContent="Reading launches in "+command+"…";
          try {
            graph=await getJSON("/api/graph?"+new URLSearchParams({file:state.file,root:state.pkg,command}));
          } catch(e) { if (rev===revision) status(e.message,true); return; }
          if (rev!==revision) return;
        }
        for (const n of graph?.nodes || []) {
          if (n.kind!=="launch" || (nodes.length===1 && nodes[0]===n.id)) continue;
          const option={label:n.label+" · L"+n.line+" · "+command,
            base:{file:state.file,command,nodeIds:[n.id]}};
          choices.push(option);
          if (!preferred && state.view==="nodes" && state.inspected===n) preferred=option;
        }
      }
    }
    if (!choices.length) {
      about.textContent=kernel ? "No launch sites found for @"+state.kernel+". Open a calling program or a file with check.benchmark records." :
        "No kernel launches in this command. Open a child command or a file with check.benchmark records.";
      return;
    }
    if (choices.length===1) preferred=choices[0];
    if (!preferred) target.add(new Option("Choose a launch site…",""));
    choices.forEach((item,i)=>target.add(new Option(item.label,String(i))));
    target.value=preferred ? String(choices.indexOf(preferred)) : "";
    $("targetLabel").hidden=authored;
    target.onchange=()=>{
      const choice=choices[target.value];
      selection.available=!!choice;
      selection.base=choice && {root:state.pkg,...choice.base};
      fields.hidden=!choice;
      about.textContent=!choice ? "Choose a launch site to enable Prepare sweep." :
        authored ? "Use the configurations and trials defined by the selected benchmark." :
        choice.kernelSite ? "Sweep the original @"+state.kernel+". Saved variants and draft edits are excluded." :
        "Each launch runs separately on synthetic inputs. Inactive launches are skipped.";
      reset();
      if (!choice) return;
      $("sweepName").value=authored ? record || state.file.split("/").pop() : choice.base.command;
      axis.replaceChildren(new Option("Tokens",""));
      inputs.replaceChildren();
      if (!authored) {
        for (const [key,v] of Object.entries(workspace.config)) input("config",key,v,key);
        if (choice.base.file===state.file && choice.base.command===state.command) {
          for (const kind of ["params","bufferBytes"]) for (const [key,v] of Object.entries(state.bench[kind]))
            input(kind,key,v,key);
        }
      }
    };
    target.onchange();
  }
  function request() {
    const base={...selection.base,batch:$("sweepBatch").valueAsNumber,name:$("sweepName").value,
      assumptions:$("sweepNote").value};
    if (selection.authored) return base;
    const values=$("sweepValues").value.trim().split(/[,\s]+/).map(Number);
    const [kind,key]=axis.value.split(":");
    if (!values.every(v=>Number.isSafeInteger(v) && v>=(kind==="config"?0:1))) throw Error("Enter whole values for the sweep.");
    for (const el of inputs.querySelectorAll("input")) {
      if (el.value==="" || el.disabled) continue;
      const {kind,key}=el.dataset;
      (base[kind]??={})[key]=el.valueAsNumber;
    }
    base.isolated=$("sweepIsolate").checked;
    base.workloads=values.map(v=>kind ? {tokens:selection.tokens,[kind]:{[key]:v},label:key+" = "+v} : {tokens:v});
    return base;
  }
  function updateInputs(rows) {
    for (const r of rows) {
      for (const c of r.conditions||[]) if (c.value==null) {
        for (const key of c.expression.match(/[\w]+\.[\w.]+/g)||[])
          if (key!=="llm.tokens" && !key.startsWith("scf.")) input("config",key,null,key);
      }
      for (const a of r.args||[]) {
        const key=a.kernel+"."+a.arg;
        if (a.kind==="buffer" && a.source!=="default") continue;
        if (!["workload","scalar","buffer"].includes(a.kind)) continue;
        input(a.kind==="buffer"?"bufferBytes":"params",key,null,
          a.arg+(a.kind==="buffer"?" (bytes)":a.source==="default"?" (required)":" (auto)"));
      }
    }
  }
  function preview(plan) {
    updateInputs(plan.rows);
    const ok=!plan.issues.length;
    const cost=(key,bytes)=>ok ? '<td><input class="filter" aria-label="Bytes '+esc(key)+'" data-cost="'+esc(key)+
      '" data-field="bytes" placeholder="'+(bytes??"Unknown")+'" type="number" min="1"></td>'+
      '<td><input class="filter" aria-label="FP32 operations '+esc(key)+'" data-cost="'+esc(key)+
      '" data-field="flops" placeholder="Optional" type="number" min="1"></td>' : "";
    const rows=plan.rows.flatMap(r=>(r.costKeys||[r.id]).map(key=>{
      const args=(r.args||[]).map(a=>a.arg+" "+number(a.bytes??a.value)+(a.bytes?" B":"")).join(" · ");
      return '<tr><td>'+esc(r.label)+'</td><td>'+esc(r.kernel ? r.kernel+" · L"+r.line : key)+
        '<small>'+esc(args)+'</small></td><td>'+esc(r.state)+(r.repeated?" · same inputs":"")+'</td>'+
        (r.state==="inactive" && ok ? '<td colspan="2">Skipped</td>' : cost(key,r.bytes))+'</tr>';
    })).join("");
    status(plan.issues.join("\n"),!ok);
    view.innerHTML='<div class="sweepTable"><table><thead><tr><th>Workload</th><th>Target &amp; inputs</th><th>Branch</th>'+
      (ok?'<th>Bytes per op</th><th>FP32 FLOPs per op</th>':'')+'</tr></thead><tbody>'+rows+'</tbody></table></div>';
    if (!ok) return;
    view.insertAdjacentHTML("beforeend",'<p>Bytes assume one pass over dense views per read or write. Override with logical traffic if needed. Count one FP32 FMA as two FLOPs. Leave unknown work blank for a partial estimate.</p>'+
      '<div class="row"><button class="btn primary" id="sweepRun">Calibrate &amp; run on GPU</button>'+
      '<span class="muted small">Reserve the GPU before running. Release it when the sweep ends.</span></div>');
    $("sweepRun").onclick=()=>run(plan);
  }
  $("sweepPlan").onclick=async()=>{
    if (![...fields.querySelectorAll("input")].every(el=>el.reportValidity())) return;
    reset();
    const id=revision;
    $("sweepPlan").disabled=true;
    status("Resolving branches and linking inputs…");
    try {
      const plan=await postJSON("/api/roofline/prepare",request());
      if (id===revision) preview(plan);
    } catch(e) { if (id===revision) status(e.message,true); }
    finally { if (id===revision) $("sweepPlan").disabled=false; }
  };
  fields.oninput=()=>{
    for (const el of inputs.querySelectorAll("input"))
      el.disabled=axis.value===el.dataset.kind+":"+el.dataset.key;
    reset();
  };
  async function run(plan) {
    const costs={};
    for (const el of view.querySelectorAll("[data-cost]")) {
      if (!el.reportValidity()) return;
      if (el.value) (costs[el.dataset.cost]??={})[el.dataset.field]=el.valueAsNumber;
    }
    running=true;
    fields.disabled=target.disabled=history.disabled=$("sweepPlan").disabled=true;
    view.replaceChildren();
    status("Checking the copy, FP32 and tiny dispatch references…");
    const timer=setInterval(async()=>{
      try {
        const r=await getJSON("/api/roofline?id="+plan.id);
        if (running && r.reference) status("Running on "+r.reference.device.name+" · "+r.measurements.length+" measurements saved");
      } catch { /* The server may still be staging the sweep. */ }
    },1200);
    try {
      show(await postJSON("/api/roofline/run",{id:plan.id,costs}));
      await window.refreshSweeps();
      populate(plan.id);
    } catch(e) { status(e.message+" Check history before retrying.",true); }
    finally {
      clearInterval(timer); running=false;
      fields.disabled=target.disabled=history.disabled=$("sweepPlan").disabled=false;
    }
  }
  function populate(id) {
    history.replaceChildren(new Option("New sweep",""),...recent.map(r=>new Option(title(r),r.id)));
    history.value=id||"";
  }
  async function load() {
    const id=history.value;
    $("sweepSetup").hidden=!!id;
    if (!id) { setup(); return; }
    view.replaceChildren(); status("Loading saved workloads…");
    const rev=++revision;
    try {
      const result=await getJSON("/api/roofline?id="+id);
      if (rev===revision) show(result);
    } catch(e) { if (rev===revision) status(e.message,true); }
  }
  async function open(latest,editor=false) {
    if (running) { box.showModal(); return; }
    fromEditor=editor;
    await window.refreshSweeps();
    populate(latest?recent[0]?.id:"");
    box.showModal(); load();
  }
  history.onchange=load;
  $("sweepClose").onclick=()=>box.close();
  $("kernelSweep").onclick=()=>open(false,true);
  $("openSweep").onclick=()=>open(false);
  $("latestSweep").onclick=()=>open(true);

  function chart(items,rates) {
    // Decimal log axes so small decodes and long prefill cases can share the plot.
    const points=items.filter(m=>m.model.intensity);
    if (!points.length) return "";
    const ridge=rates.fp32TFLOPs*1000/rates.bandwidthGBs;
    const xs=points.map(m=>m.model.intensity);
    const ys=points.map(m=>m.model.effectiveTFLOPs);
    const lo=values=>Math.floor(Math.log10(Math.min(...values)*0.8));
    const hi=values=>Math.ceil(Math.log10(Math.max(...values)*1.25));
    const a=lo([...xs,ridge]), b=hi([...xs,ridge]), c=lo([...ys,rates.fp32TFLOPs]),
      d=hi([...ys,rates.fp32TFLOPs]);
    const x=n=>75+685*(Math.log10(n)-a)/(b-a);
    const y=n=>194-166*(Math.log10(n)-c)/(d-c);
    const tick=n=>Math.abs(n)>3?"1e"+n:String(10**n);
    let grid="";
    for (let i=a;i<=b;i+=Math.ceil((b-a)/9)) grid+='<path d="M'+x(10**i)+' 28v166"/><text x="'+x(10**i)+'" y="214">'+tick(i)+'</text>';
    for (let i=c;i<=d;i+=Math.ceil((d-c)/6)) grid+='<path d="M75 '+y(10**i)+'h685"/><text x="43" y="'+(y(10**i)+4)+'">'+tick(i)+'</text>';
    const start=Math.max(10**a,10**c*1000/rates.bandwidthGBs);
    const dots=points.map(m=>'<circle tabindex="0" data-i="'+items.indexOf(m)+'" cx="'+x(m.model.intensity)+'" cy="'+y(m.model.effectiveTFLOPs)+'" r="5"><title>'+
      esc(m.label+" · "+m.benchmark+" · "+m.model.effectiveTFLOPs.toPrecision(3)+" TFLOP/s")+'</title></circle>').join("");
    return '<svg class="roofPlot" viewBox="0 0 820 247" role="img" aria-label="FP32 throughput versus operations per byte">'+
      grid+'<text x="75" y="16">TFLOP/s</text><text x="417" y="239">Arithmetic intensity · FLOPs per byte</text>'+
      '<path class="ceiling" d="M'+x(start)+' '+y(start*rates.bandwidthGBs/1000)+' L'+x(ridge)+' '+y(rates.fp32TFLOPs)+' H760"/>'+dots+'</svg>';
  }

  function show(r) {
    $("sweepSetup").hidden=true;
    const rates=r.reference, items=r.measurements;
    status(r.error || (r.status==="complete" ? "" : r.status),r.status==="failed");
    if (!rates) return;
    const rows=items.map((m,i)=>{
      const model=m.model;
      const note=model.aboveReference ? "Above reference" : model.potential ? model.potential.toFixed(2)+"×" : "No work count";
      const unstable=m.warnings.includes("unstable_p90_to_p50");
      return '<tr data-row="'+i+'"><td><button class="ref">'+esc(m.label)+'</button><small>'+esc(m.kernel?m.kernel+" · L"+m.line:m.benchmark)+'</small>'+
        (unstable?'<small class="warn">High timing spread</small>':'')+'</td>'+
        '<td>'+us(m.p50Ns)+'</td><td>'+us(m.p90Ns)+'</td><td>'+number(model.effectiveGBs)+'</td><td>'+us(model.floorNs)+'</td>'+
        '<td>'+esc(model.aboveReference?"Uncertain":model.bound||"—")+(model.partial?" *":"")+'</td><td class="'+(model.aboveReference?"warn":"")+'">'+note+
        (model.gapNs!=null?'<small>'+us(model.gapNs)+' µs gap</small>':'')+'</td></tr>';
    }).join("");
    const metric=(label,value)=>'<div><small>'+label+'</small><strong>'+esc(value)+'</strong></div>';
    const skipped=r.rows.filter(row=>row.state==="inactive").length;
    view.innerHTML='<h3>'+esc(r.name)+' · '+esc(rates.device.name)+' · batch '+r.batch+'</h3>'+
      '<div class="sweepStats">'+metric("Checked workloads",items.length)+metric("Copy",number(rates.bandwidthGBs)+" GB/s")+
      metric("FP32 FMA",number(rates.fp32TFLOPs)+" TFLOP/s")+metric("Tiny dispatch",us(rates.dispatchNs)+" µs")+'</div>'+
      chart(items,rates)+(r.assumptions?'<p><b>Work assumptions</b> · '+esc(r.assumptions)+'</p>':'')+
      '<p>Queue completion per operation in µs. The reference time uses the slowest of one tiny dispatch, copy and FP32 work. '+
      'The gap estimates room to improve under those assumptions. Cache reuse can beat the copy reference. '+(skipped?skipped+' inactive launches skipped. ':'')+
      (items.some(m=>m.model.partial)?'* Partial estimate. Missing work can inflate the gap.':'')+'</p>'+
      '<div class="sweepTable"><table><thead><tr><th>Workload</th><th>p50 µs</th><th>p90 µs</th><th>GB/s</th><th>Ref µs</th><th>Limit</th><th>p50 / ref</th></tr></thead><tbody>'+
      rows+'</tbody></table></div><div id="sweepDetail"></div>'+
      '<details><summary>Inputs and dispatch decisions</summary><pre></pre></details>';
    view.querySelector("pre").textContent=JSON.stringify(r.rows,null,2);
    function detail(i) {
      const m=items[i], t=m.model;
      const row=r.rows.find(a=>a.id===m.id);
      for (const el of view.querySelectorAll("[data-row],[data-i]")) el.classList.toggle("picked",(el.dataset.row??el.dataset.i)===String(i));
      const hints=[
        row.state==="isolated"?"Isolated test with unresolved guards.":"",
        row.repeated?"Same prepared inputs as an earlier workload.":"",
        m.ringTargetMet===false?"The input pool is below the 128 MiB target. Cache reuse may affect timing.":"",
        t.aboveReference?"Check traffic and cache assumptions before estimating a speedup.":"",
        ...m.warnings.map(w=>w==="unstable_p90_to_p50"?"High timing spread. Repeat before drawing conclusions.":w.replaceAll("_"," "))
      ].filter(Boolean);
      $("sweepDetail").innerHTML='<strong>'+esc(m.label)+'</strong> · '+m.batches+' batches · '+m.dispatches+
        (m.dispatches===1?' dispatch':' dispatches')+' per operation'+
        (t.efficiency!=null?' · '+number(100*t.efficiency)+'% of reference throughput':'')+
        '<div class="sweepStats">'+metric("Traffic · "+m.trafficBasis,number(t.bytes)+" B")+metric("FP32 FLOPs",number(t.flops))+
        metric("Input pool",number(m.ringBytes)+" B")+metric("Separate GPU replay",us(m.replayP50Ns)+" µs")+'</div>'+
        Object.entries(t.floorsNs).map(([k,v])=>'<div class="costLine"><span>'+k+'</span><meter min="0" max="'+Math.max(...Object.values(t.floorsNs),m.p50Ns)+'" value="'+v+'"></meter>'+us(v)+' µs</div>').join("")+
        '<p class="warn">'+esc(hints.join(" "))+'</p>';
    }
    for (const el of view.querySelectorAll("[data-row],[data-i]")) {
      el.onclick=()=>detail(el.dataset.row??el.dataset.i);
      el.addEventListener("focusin",el.onclick);
    }
    if (items.length) detail(0);
  }
})();
