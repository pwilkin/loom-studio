"use strict";
const projects = (() => {
  const key = "studio.recentProjects";
  let roots = [], local = false, folder = null, revision = 0;
  let recent = [];
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(saved)) recent = saved.filter(r=>typeof r==="string").slice(0,8);
  } catch { /* Recents are optional. */ }

  function remember(root) {
    recent = [root, ...recent.filter(r=>r!==root)].slice(0,8);
    try { localStorage.setItem(key,JSON.stringify(recent)); } catch {}
    const url = new URL(location.href);
    const item = state.packages.find(p=>p.root===root);
    const id = item?.modelId;
    if (id && state.packages.filter(p=>p.modelId===id).length===1) url.searchParams.set("project",id);
    else url.searchParams.delete("project");
    history.replaceState(null,"",url);
  }

  function choices() {
    const select = $("packageSelect");
    select.replaceChildren(...state.packages.map(p=>{
      const option = new Option(p.name+(p.fileCount ? " ("+p.fileCount+" files)" : ""),p.root);
      option.title = p.root;
      return option;
    }));
    select.value = state.pkg || "";
  }

  async function catalog() {
    const data = await getJSON("/api/packages");
    roots = data.allowedRoots;
    local = data.local;
    state.packages = data.packages;
    choices();
  }

  async function start() {
    await catalog();
    const id = new URLSearchParams(location.search).get("project");
    const matches = id ? state.packages.filter(p=>p.modelId===id) : [];
    let row = matches.length === 1 && matches[0];
    if (!row && !id && !location.hash) {
      // A recently opened subfolder might not be a top-level package.
      for (const root of recent) {
        row = state.packages.find(p=>p.root===root);
        if (row) break;
        if (shared(root)) {
          try {
            const info = await folders(root);
            if (info.current) return open(info.current);
          } catch { /* Skip folders that have moved. */ }
        }
      }
    }
    if (id && !row) {
      await show();
      if (matches.length) {
        $("projectSearch").value=id;
        list();
        message("Several projects use that model ID. Choose a folder.");
      } else message("That project is unavailable. Choose a folder or another project.",true);
    } else if (row || state.packages.length) await loadPackage((row || state.packages[0]).root);
    else await show();
  }

  function message(text, error=false) {
    $("projectMessage").textContent=text;
    $("projectMessage").classList.toggle("fail",error);
  }

  function shared(path) {
    return roots.some(r=>r==="/" || path===r || path.startsWith(r+"/"));
  }

  function item(p, browse=false) {
    const button=document.createElement("button");
    button.innerHTML=icon(p.manifest?"package":"folder")+"<span></span>"+icon("next");
    const label=button.querySelector("span");
    label.textContent=p.name;
    const detail=document.createElement("small");
    detail.textContent=p.root;
    label.append(detail);
    button.onclick=()=>browse ? visit(p.root) : open(p);
    return button;
  }

  function list() {
    const q=$("projectSearch").value.trim().toLowerCase();
    const rows=$("projectRows");
    rows.replaceChildren();
    function section(title,entries) {
      const shown=entries.filter(p=>p && (p.name+" "+p.root+" "+p.modelId).toLowerCase().includes(q));
      if (!shown.length) return;
      const heading=document.createElement("h3");
      heading.textContent=title;
      rows.append(heading,...shown.map(p=>item(p)));
    }
    section("Recent",recent.map(r=>state.packages.find(p=>p.root===r)));
    section("Available projects",state.packages.filter(p=>!recent.includes(p.root)));
    message(rows.children.length ? "" : "No matching projects. Browse folders to open another.");
  }

  function tab(browse) {
    ++revision;
    $("recentTab").setAttribute("aria-pressed",String(!browse));
    $("browseTab").setAttribute("aria-pressed",String(browse));
    $("projectSearch").hidden=browse;
    $("folderForm").hidden=!browse;
    $("projectActions").hidden=true;
    $("projectRows").replaceChildren();
    message("");
  }

  async function show() {
    $("projectDialog").showModal();
    $("projectSearch").value="";
    tab(false);
    $("projectSearch").focus();
    const id=revision;
    message("Looking for projects…");
    try {
      await catalog();
      // Recover remembered subfolders inside a shared root.
      for (const path of recent) {
        if (state.packages.some(p=>p.root===path) || !shared(path)) continue;
        try {
          const info=await folders(path);
          if (info.current) state.packages.push(info.current);
        } catch { /* No longer available. */ }
      }
      if (id===revision) { choices(); list(); }
    } catch (e) { message(e.message,true); }
  }

  const folders = path=>getJSON("/api/folders?"+new URLSearchParams({path}));
  async function visit(path) {
    tab(true);
    const id=revision;
    $("folderPath").value=path;
    $("folderUp").disabled=!path;
    message("Reading folders…");
    try {
      const data=await folders(path);
      if (id!==revision) return;
      folder=data;
      $("folderPath").value=data.path;
      $("folderPath").scrollLeft=$("folderPath").scrollWidth;
      $("projectRows").replaceChildren(...data.folders.map(p=>item(p,true)));
      $("projectActions").hidden=!data.current;
      if (data.current) {
        $("folderName").textContent=data.current.name;
        $("openFolder").textContent=shared(data.path) ? "Open folder" : "Share and open";
      }
      message(data.path && !shared(data.path) ? "This shares the folder’s Loom sources with everyone who can reach Studio." :
        local ? "Browse folders or enter a path on the Studio host." :
        "Showing shared folders. Add other folders from Studio on localhost.");
    } catch(e) { if (id===revision) message(e.message,true); }
  }

  async function open(p) {
    const id=++revision;
    message("Opening "+p.name+"…");
    try {
      if (!shared(p.root)) {
        await api("/api/projects",{method:"POST",headers:{"Content-Type":"application/json","X-Studio-Project":"add"},
                                   body:JSON.stringify({root:p.root})});
        await catalog();
      }
      const data=await getJSON("/api/files?"+new URLSearchParams({root:p.root}));
      if (id!==revision) return;
      if (!data.files.length) throw new Error("No Loom files here. Choose another folder.");
      const row = state.packages.find(x=>x.root===p.root);
      if (row) row.fileCount = data.files.length;
      else state.packages.push({...p,fileCount:data.files.length});
      choices();
      $("projectDialog").close();
      await loadPackage(p.root,data);
    } catch (e) {
      if (id===revision) {
        if (!$("projectDialog").open) $("projectDialog").showModal();
        message(e.message,true);
      }
    }
  }

  function bind() {
    $("openProject").onclick=show;
    $("closeProject").onclick=()=>$("projectDialog").close();
    $("projectDialog").onclose=()=>++revision;
    $("recentTab").onclick=()=>{tab(false);list();};
    $("browseTab").onclick=()=>visit("");
    $("projectSearch").oninput=list;
    $("folderPath").oninput=()=>{
      ++revision;
      $("projectActions").hidden=true;
      $("projectRows").replaceChildren();
      message("Press Enter to browse this folder.");
    };
    $("folderForm").onsubmit=e=>{e.preventDefault();visit($("folderPath").value.trim());};
    $("folderUp").onclick=()=>visit(folder?.parent || "");
    $("openFolder").onclick=()=>open(folder.current);
  }
  return {start,bind,remember};
})();
