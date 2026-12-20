# Connect an assistant to Loom Studio

Start Studio with `loom-studio` or run `./run.sh` from the checkout. Open [Studio](http://127.0.0.1:8090) and
select a program or kernel. Open **Assistant** and choose
**Preview** to inspect the current selection. The `workspace` tool uses the
latest selection from a loopback browser. A question from the panel carries
its own selection, including when you use a paired LAN tab.

## Answer questions from Studio

1. Connect the MCP client using stdio or HTTP below. Start its listener.
2. Open **Assistant**. On localhost, select a client. On a LAN device,
   ask the client to call `assistant_pair`. Enter the single-use code
   within two minutes. Leave the MCP bearer token on the host.
3. Choose **Preview** to check what the client will receive. Uncheck
   **Include selection** to omit source, dispatch decisions, variant
   history and measurements. Studio includes up to eight previous
   messages with this client. **Clear** starts a fresh conversation.
4. Type a question and press Enter. **Listening** means the client is
   waiting. **Connected** means it can collect the question later.

### Keep the connection

Give each assistant its own private key using one of these options.

- **Local agent helper**. Run `python3 server/assistant_client.py --name my-agent`
  from the agent's terminal. The helper connects over authenticated loopback
  HTTP. It creates a private key in `~/.config/loom-studio/assistants/my-agent.key`,
  shows a code on first use and renews idle waits automatically. Start it
  with the same name to reconnect. Use `--pair` for another browser or
  if the original code expired.
- **Stdio**. Append `--assistant-key-file` and an absolute path in a private
  directory to the configuration below. The bridge creates the key if absent.
- **HTTP**. Configure the client to send a separate random 32-byte key
  encoded as 64 lowercase hex characters in `X-Studio-Assistant-Key` on
  `initialize`. Keep it in the client's secret store. The bearer token
  still authenticates access to the MCP endpoint.

Use a distinct key for each agent. Reconnecting with the same key takes
over that identity. Matching names alone never grant access. An unkeyed
client can still pair for one connection.

The default LAN pairing stays in the current tab for up to eight hours.
For a keyed client, select **Remember this browser for 7 days** when
entering the code to keep the pairing across browser and Studio restarts.
Studio stores the grant in local storage on that browser and a hash of
the credential in `var/assistant-pairings.json` on the host. **Unpair**
revokes the grant and cancels its pending question. Use a trusted device
on a trusted LAN. The web app uses plain HTTP, and pairing controls only
the Assistant.

### Keep listening

The local helper prints one JSON line per question with the selected
context. The agent sends one line such as `{"reply":"The launch uses 40 groups."}`
on stdin. The helper calls `assistant_reply`, prints the delivery result
and immediately listens again. Stop it with Ctrl+C. It handles MCP transport.
It cannot start a model or wake an agent that has ended its turn.

For other clients, choose the mode they support.

- **MCP sampling**. Call `assistant_listen` with `{"continuous":true}` for
  repeated questions within one call. The default window is one hour.
  The client must advertise sampling and allow a long-running tool call.
  Studio sends [sampling/createMessage](https://modelcontextprotocol.io/specification/2025-11-25/client/sampling)
  on the originating call. The client chooses the model and can decline.
  HTTP clients must return the `Mcp-Session-Id` header and accept
  `text/event-stream`. Stdio clients send the response on stdin.
- **Agent reply**. Call `assistant_listen` again after each idle result
  and after each reply. A single wait defaults to 40 seconds. An incoming
  question includes `request`, `question`, `history` and `context`. Call
  `assistant_reply` with that `request` and the answer as `reply` on the
  same connection. Use `manual=true` to skip sampling.

Both modes accept `seconds` up to 28,800. Use shorter waits with automatic
renewal for clients with short tool timeouts. HTTP sessions that pair,
listen or use a key expire after eight idle hours. Other HTTP sessions
expire after five idle minutes.

Studio holds one queued question per client for an hour. **Paired · Offline**
lets a browser queue it for a keyed client. After pickup, the client has
an hour to answer. **Cancel** rejects late replies. A client may still finish
work it already started. If the client disconnects after pickup, Studio
returns the draft and never replays that work. Reloading the tab resumes
polling the same ticket. Questions live in memory and end on a Studio restart.
Studio keeps completed replies available for 15 minutes.

## Option 1 — stdio

Use **Show stdio configuration** for the paths and port on this machine.
Replace the example path with the absolute path shown in Studio. The default installation puts the script under `~/.local/share/loom-studio/app/server/`.
For clients that accept an `mcpServers` object, add this entry and reload
the client. Keep Studio running because the bridge calls its local API.

```json
{
  "mcpServers": {
    "loom-studio": {
      "command": "python3",
      "args": ["/absolute/path/to/loom-studio/server/mcp_server.py", "--studio-port", "8090"]
    }
  }
}
```

Add `--read-only` to the argument list to hide writes and benchmark
preparation. The default allows saving experiments and preparing suites.
Only `--allow-gpu` enables GPU calls. Each stdio client has its own access
setting, independent of the HTTP bridge.

## Option 2 — Streamable HTTP

Point a local MCP client at `http://127.0.0.1:8766/mcp`. Configure its
Authorization header with the Bearer scheme and the contents of
`~/.config/loom-studio/mcp-token`. The launcher creates this private file
on first use. Supply the value through your client's secret store and
keep it out of prompts and shared configuration. The endpoint accepts
local clients without a browser Origin header.

Set these variables before starting Studio. Stop and restart it to
change the settings.

| Setting | Effect |
|---|---|
| `LOOM_STUDIO_MCP_PORT=8766` | HTTP port. Set to 0 for stdio only. |
| `LOOM_STUDIO_MCP_ACCESS=read` | Inspect programs and results, pair a browser and answer questions. |
| `LOOM_STUDIO_MCP_ACCESS=edit` | Default. Also preview and save variants and prepare benchmarks. |
| `LOOM_STUDIO_MCP_ACCESS=gpu` | Also allow GPU execution with a caller-supplied grant. |

Running `python3 server/app.py` directly starts only the web app unless
you pass `--mcp-port 8766`. Access settings apply to the bridge. The local
Studio web API remains available to other local processes.

## Try it

> Explain which kernel would run at the selected launch for 8 and 17
> tokens. Show the guard and line number. Flag any unresolved inputs.

> Starting from the selected four-token MV kernel, preview a change to
> eight rows. Keep local edits, show the diff and wait before saving.
> Summarize any existing measurements for this kernel.

| Task | Tools |
|---|---|
| Pair a LAN tab, listen and reply | `assistant_pair`, `assistant_listen`, `assistant_reply` |
| Find the current selection or discover a program | `workspace`, `packages`, `files`, `program_query` |
| Inspect a workload and source | `command_graph`, `dispatch`, `kernel_graph`, `source_read` |
| Review provenance and history | `assistant_context`, `generation`, `variant_read`, `comparisons` |
| Create an experiment | `variant_preview`, `variant_save`, `variant_compare` |
| Inspect or prepare suites | `benchmark_suites`, `benchmark_result`, `benchmark_prepare` |
| Run a prepared suite with GPU access | `benchmark_run` |
| Plan workloads and inspect saved results | `roofline_prepare`, `roofline_history`, `roofline_result` |
| Calibrate and measure with GPU access | `roofline_run` |

For a multi-file program, call `files` with the project `root` from
`packages`. Use the returned `entry.file` and `entry.command` with
`command_graph`, passing the same `root` to resolve buffer access in
libraries. To locate a definition, call `program_query` with `file`,
`root`, `dataset="definitions"` and a query such as
`"kernel:nc_packet_decode"`. Each result gives the implementation file
and line. Use that file with `kernel_graph` or `source_read`.

For a reproducible edit, call `generation` with the absolute `file` and
kernel `name` without `@`. Copy `hash` and `fileHash` to `variant_preview`.
Pass either `settings` such as `{"R":8}` or the complete `source`.
Include `parent` to branch from a saved variant. Review the diff, then
call `variant_save` with the same inputs and the preview's `sourceHash`.
In the browser, **Edit variants → Refresh history** loads the saved result.

For a library kernel, use `generation` with `root`, the implementation
`file`, kernel `name` and `dataset="sites"`. Pick a row containing the caller
file, command and launch ID. For `variant_compare`, pass the implementation
as `file`, the launch file as `caller`, plus `root`, `command`, one launch
ID in `nodeIds`, the saved ID in `variant` and the desired `tokens`.
The default `run=false` links both versions on the CPU. Use `params`
and `bufferBytes` keyed by `kernel.argument` to override inputs.

For `benchmark_prepare`, use the **caller** as `file`. This example uses the
NemoChonk release. Substitute the absolute project directory for `<root>`
and check the site ID against the installed source.

```json
{
  "root": "<root>",
  "file": "<root>/program/nc_epoch.loom",
  "command": "nc_lin_q8_0_relu2_f16",
  "nodeIds": ["n88"],
  "tokens": 4,
  "params": {"nc_relu_sqr_clamp16_inplace.cols": 4096},
  "name": "relu-example",
  "mode": "capture"
}
```

Resolve any `issues` and review `argInfo` before running. Pass the returned
`suite`, `mode` and `digest` to `benchmark_run` with the GPU grant. Prepare
again with the same inputs and `mode="verify"` and run with the new digest
to check the capture and measure timing. To use existing `check.benchmark`
records instead, prepare with `root`, `file`, `name`, `mode="authored"` and
an optional list of names in `benchmarks`. Omit `command` and `nodeIds`.
Use `benchmark_suites` to find run IDs and `benchmark_result` with `suite`
and `runId` to read a saved result without using the GPU.

**Workload sweeps.** For the same caller and launch, call `roofline_prepare`
using the absolute paths from `files`. A launch sweep supports up to 32
workload and launch pairs. Each point can override the top-level `params`,
`config` and `bufferBytes`.

```json
{
  "root": "<root>",
  "file": "<root>/program/nc_epoch.loom",
  "command": "nc_lin_q8_0_relu2_f16",
  "nodeIds": ["n88"],
  "batch": 32,
  "config": {"nc.linear_mode": 0, "nc.decode_mode": 0},
  "params": {"nc_relu_sqr_clamp16_inplace.cols": 4096},
  "workloads": [{"tokens": 4}, {"tokens": 256}],
  "assumptions": "Six FP32 arithmetic operations per positive input. Excludes exp and branches."
}
```

Resolve `issues` and review each row's inputs and branch state. With GPU
access enabled, call `roofline_run` with the single-use `id`, a fresh
`gpuGrant` and optional `costs` such as
`{"w1-n88":{"flops":98304},"w2-n88":{"flops":6291456}}`. Supply `bytes`
to override a dense traffic estimate. For a dependent fragment, prepare
`mode="authored"` with `root`, `file` and optional `benchmarks` instead of
launches and workloads. Use the returned `costKeys` for per-configuration
or per-sample counts. The key `authored` supplies common counts.

Use `roofline_history` and `roofline_result` to check progress and read
results by ID. Compare `p50Ns` with `model.floorNs`. Check `partial`,
`aboveReference`, `ringTargetMet` and warnings before interpreting the gap.
The host completion score and device replay measure separate executions.

**GPU access requires a queue slot.** Before `variant_compare` with
`run=true`, `benchmark_run` or `roofline_run`, the caller must acquire the `gpu`
resource from `hardware_queue`, pass the active grant ID as `gpuGrant`
and release it immediately after execution. The bridge checks for a
nonempty ID. It cannot acquire or validate the slot. If a call times
out, check the comparison history and running job before retrying.

List tools return `rows`, `total` and `nextOffset`. Pass `nextOffset`
as `offset` until it is null. Use `query` to filter rows and `limit`
to change the page size (default 20, maximum 1000). Use `includeSource`
on `assistant_context` when you need source excerpts. For full definitions
request `generation` with `dataset="source"` or use `variant_read`.
