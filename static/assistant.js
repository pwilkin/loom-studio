/* Only the pairing can be remembered across browser sessions. */
"use strict";
const assistantPanel = (() => {
  let tab = sessionStorage.getItem("studioPair") || localStorage.getItem("studioPair") || "";
  let pairNote = "";
  let clients = [], selected = "", chatOwner = "", pending = null, refreshing = false;
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);

  function request(route, body) {
    const headers = {"Content-Type":"application/json"};
    if (tab && !local) headers["X-Studio-Tab"] = tab;
    return api("/api/assistant/" + route, {
      method: body ? "POST" : "GET", headers, body: JSON.stringify(body), cache: "no-store"
    });
  }

  function forgetPair() {
    if (localStorage.getItem("studioPair") === tab) localStorage.removeItem("studioPair");
    sessionStorage.removeItem("studioPair");
    tab = selected = pairNote = "";
    clearChat();
  }

  function clearChat() {
    state.chat = [];
    chatOwner = "";
    $("chatLog").querySelectorAll(".chat-msg").forEach(m => m.remove());
    $("chatIntro").hidden = false;
    $("clearChat").hidden = true;
  }

  function updateControls() {
    const client = clients.find(c => c.id === selected);
    $("btnSend").disabled = !!pending || !client || client.busy || !$("chatInput").value.trim();
    $("clientSelect").disabled = !!pending;
    $("clearChat").disabled = !!pending;
    $("unpair").disabled = !!pending;
    $("attachSelection").disabled = !!pending;
    $("btnCancel").hidden = !pending?.ticket;
    $("btnSend").hidden = !!pending;
    $("chatHint").textContent = pending ? "You can keep exploring while you wait." :
      client ? "Enter to send · Shift + Enter for a new line" : "Your draft stays here until you send it.";
  }

  function renderStatus(data) {
    if (data.pairing && tab && !local) forgetPair();
    clients = data.offline ? [{...data.offline, offline:true}] : data.clients;
    const selector = $("clientSelect");
    if (!pending && !clients.some(c => c.id === selected)) {
      selected = clients.length === 1 && (!chatOwner || chatOwner === clients[0].id) ? clients[0].id : "";
    }
    const names = clients.map(c => c.name + " · " + (c.transport || "Offline"));
    const options = clients.map((c,i) => [c.id, names[i] +
      (names.indexOf(names[i]) !== names.lastIndexOf(names[i]) ? " · " + c.id.slice(0,5) : "")]);
    if (!selected) options.unshift(["", "Choose an MCP client"]);
    const next = JSON.stringify(options);
    if (selector.dataset.options !== next) {
      selector.replaceChildren(...options.map(([id,text]) => new Option(text,id)));
      selector.dataset.options = next;
    }
    selector.value = selected;
    selector.hidden = !clients.length;
    $("pairBox").hidden = !data.pairing;
    $("unpair").hidden = !data.paired;
    const client = clients.find(c=>c.id === selected);
    const badge = $("clientStatus"), help = $("clientHelp");
    badge.classList.toggle("online", !!client && !client.offline);
    if (data.error) {
      badge.textContent = "Studio unavailable";
      help.textContent = data.error;
    } else if (data.pairing) {
      badge.textContent = "Pair this browser";
      help.textContent = "Ask your MCP client to call assistant_pair. Enter the single-use code here within two minutes.";
    } else if (client?.offline) {
      badge.textContent = "Paired · Offline";
      help.textContent = client.name + " can reconnect with its private key. Studio holds a queued question for one hour.";
    } else if (!client) {
      badge.textContent = clients.length ? "Choose a client" : "No MCP client connected";
      help.textContent = clients.length ? "Only the selected client receives your question." :
        data.paired ? "The paired client disconnected. Unpair to connect again." :
        "Connect your assistant to Loom Studio, then ask it to call assistant_listen.";
    } else {
      const mode = client.sampling ? "MCP sampling" : "Agent reply";
      const status = client.listening ? "Listening" : client.busy ? "Busy" :
        client.age > 60 ? "Idle · " + Math.floor(client.age / 60) + " min" : "Connected";
      badge.textContent = status + " · " + mode;
      help.textContent = pending ? "" : client.busy ? "This client has a pending question." :
        client.listening ? "Ready for your next question." :
        "Studio will hold your question until the client listens, for up to one hour.";
      if (data.paired && !pending) {
        const scope = data.remembered ? "Remembered until " + new Date(data.until * 1000).toLocaleDateString() + "." :
          pairNote || (client.resumable ? "Paired in this tab." : "Paired for this connection only.");
        help.textContent += " " + scope;
      }
    }
    help.hidden = !help.textContent;
    updateControls();
  }

  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    const prior = tab;
    try {
      const data = await request("clients");
      if (tab === prior) renderStatus(data);
    } catch (e) {
      renderStatus({clients:[],error:e.message});
    } finally {refreshing = false;}
  }

  function add(role, text) {
    $("chatIntro").hidden = true;
    $("clearChat").hidden = false;
    const row = document.createElement("div");
    row.className = "chat-msg " + role;
    row.textContent = text;
    $("chatLog").append(row);
    $("chatLog").scrollTop = $("chatLog").scrollHeight;
    return row;
  }

  async function send() {
    const input = $("chatInput"), message = input.value.trim();
    if (pending || $("btnSend").disabled || !message) return;
    if (chatOwner && chatOwner !== selected) clearChat();
    const context = $("attachSelection").checked ? currentSelection() : {};
    const client = clients.find(c => c.id === selected);
    chatOwner = selected;
    pending = {client: selected, message, context, history: state.chat.slice(-8)};
    $("clientHelp").hidden = true;
    input.value = "";
    add("user", message);
    const row = add("progress", "Sending to " + client.name + "…");
    updateControls();
    try {
      const result = await request("chat", pending);
      pending.ticket = result.ticket;
      sessionStorage.setItem("studioTurn", JSON.stringify({ticket:pending.ticket, client:selected, name:client.name, message}));
    } catch (e) {
      failed(row, message, e);
      return;
    }
    await follow(row, client.name, message);
  }

  function failed(row, message, error) {
    row.className = "chat-msg problem";
    row.textContent = error.message;
    if (!$("chatInput").value) $("chatInput").value = message;
    finish();
  }

  function finish() {
    sessionStorage.removeItem("studioTurn");
    pending = null;
    updateControls();
    refresh();
  }

  async function follow(row, name, message) {
    updateControls();
    let result = {state:"waiting"}, retry = 0;
    try {
      while (result.state === "waiting" || result.state === "answering") {
        const label = retry ? "Reconnecting to Studio…" : pending.cancel ? "Cancelling…" :
          result.state === "waiting" ? "Queued for " + name + ". Waiting for the client to listen…"
          : name + " received your question. Waiting for an answer…";
        if (row.textContent !== label) row.textContent = label;
        await new Promise(resolve => setTimeout(resolve, Math.min(8000, 750 * 2 ** retry)));
        try {
          result = await request("turn", {ticket:pending.ticket, cancel:pending.cancel});
          retry = 0;
        } catch (e) {
          if (!(e instanceof TypeError)) throw e;
          retry = Math.min(4, retry+1); // Retry the ticket lookup, never resubmit a question.
        }
      }
      if (result.state !== "answered") throw new Error(result.reason || "Question cancelled.");
      row.className = "chat-msg assistant";
      row.textContent = result.reply;
      const label = document.createElement("div");
      label.className = "small muted";
      label.textContent = [name,result.model].filter(Boolean).join(" · ");
      row.prepend(label);
      state.chat.push({role:"user",content:message},{role:"assistant",content:result.reply});
      $("chatLog").scrollTop = $("chatLog").scrollHeight;
    } catch (e) {
      failed(row, message, e);
      return;
    }
    finish();
  }

  function bind() {
    $("mcpSetup").hidden = !local;
    $("clientSelect").onchange = () => {
      selected = $("clientSelect").value;
      if (chatOwner !== selected) clearChat();
      updateControls();
      refresh();
    };
    $("pairBox").onsubmit = async e => {
      e.preventDefault();
      try {
        const remember = $("rememberPair").checked;
        const result = await request("pair", {code:$("pairCode").value.trim(), remember});
        pairNote = remember && !result.remembered ? "This client has no private key. Pairing lasts for this connection only." : "";
        tab = result.token;
        sessionStorage.setItem("studioPair",tab);
        if (result.remembered) localStorage.setItem("studioPair", tab);
        $("pairCode").value = "";
        $("pairError").textContent = "";
        await refresh();
      } catch (err) { $("pairError").textContent = err.message; }
    };
    $("unpair").onclick = async () => {
      try { await request("unpair", {}); }
      catch (e) { $("clientHelp").textContent = e.message; return; }
      forgetPair();
      refresh();
    };
    $("clearChat").onclick = clearChat;
    $("attachSelection").onchange = () => {
      $("inspectContext").disabled = !$("attachSelection").checked;
    };
    $("btnCancel").onclick = () => {
      if (pending) pending.cancel = true;
    };
    $("btnSend").onclick = send;
    $("chatInput").oninput = updateControls;
    $("chatInput").onkeydown = e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
    };
    document.querySelectorAll("#chatIntro button").forEach(b => {
      b.onclick = () => {
        $("chatInput").value = b.textContent;
        $("chatInput").focus();
        updateControls();
      };
    });
    const saved = sessionStorage.getItem("studioTurn");
    if (saved) {
      pending = JSON.parse(saved);
      selected = chatOwner = pending.client;
      add("user", pending.message);
      follow(add("progress", "Checking question…"), pending.name, pending.message);
    }
    setInterval(() => {
      if (!document.hidden && $("tab-assistant").getClientRects().length) refresh();
    }, 2500);
  }

  return {bind,refresh};
})();
