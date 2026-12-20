# Loom Studio

[Illustrated guide](https://pwilkin.github.io/loom-studio/) · [Local guide](docs/index.html) · [Connect an assistant](MCP.md)

Explore Loom programs, trace workload decisions, edit kernel variants and
check them against the installed definitions. An MCP client can follow the
browser selection, inspect the same graphs and save experiments.

The server uses the Python standard library and the frontend uses vanilla
JavaScript. Studio includes a [subset of the Loom starter](server/starter/README.md).
Benchmarking uses Loom tools from `~/loom/.venv` (override with `LOOM_VENV`).

## Install on Linux

You need Python 3.11 or newer, Bash, GNU coreutils and `setsid` from util-linux.
The viewer, editor and MCP bridge work without a GPU, model weights or a Loom SDK.

```bash
git clone https://github.com/pwilkin/loom-studio.git
cd loom-studio
./install.sh
~/.local/bin/loom-studio
```

Open [Pulse](http://127.0.0.1:8090/?project=studio%2Fpulse), the bundled
example. Click **Open command graph → Dispatch** and change **Tokens** from
4 to 1. Watch `square_batch` give way to `square_single`. Open **L10**
to see where the result goes. For the full walkthrough, open
`docs/index.html` in a browser.

Use `loom-studio stop` to stop the installed app. If `~/.local/bin` is
outside your PATH, use `~/.local/bin/loom-studio stop`. To upgrade, stop
Studio, update the checkout and rerun the installer. It replaces only the
managed app directory. Projects, variants and results stay in
`~/.local/share/loom-studio/var`. Pass `--prefix DIR` to install under a
different directory. The launcher accepts `start PORT HOST` and uses
the same defaults as the source scripts below.

For benchmarks, set `LOOM_VENV` before starting Studio. It should contain
`bin/loom-link` for preparation and `bin/loom-test` and `bin/loom-benchmark`
for measurements. GPU runs also use a systemd user session.

## Run from source

```bash
./run.sh                    # http://127.0.0.1:8090  (local only, default)
./run.sh 8090 0.0.0.0       # bind all interfaces — LAN access
./stop.sh
```

Open http://127.0.0.1:8090 (or `http://<lan-ip>:8090` when bound to
`0.0.0.0`). The startup log prints the LAN URL.

The launcher also starts an authenticated MCP endpoint on loopback port
8766. See [Connect an assistant](MCP.md) for stdio, HTTP and access settings.
Use `LOOM_STUDIO_MCP_PORT=0 ./run.sh` to disable the HTTP bridge.

**Keep Studio on loopback for editing.** The web app has no login. Anyone
with network access to a LAN instance can read programs and start legacy
benchmarks. Variant writes, program export and browser selection require
a local connection. The MCP token protects only the MCP endpoint.

## Open a project

Choose **Open project** and search by name or path. The browser remembers
the last eight projects. For a registered project with a unique model ID,
bookmark the URL to reopen it on another device.

To add a project, open Studio on **localhost**. Choose **Open project →
Browse folders**, enter the folder on the Studio host and press Enter.
Choose the directory containing `model.json` or a directory with `.loom`
files. **Share and open** gives everyone who can reach Studio access to the
folder's Loom sources, including subdirectories. Studio saves these roots
in `var/projects.json`. LAN browsers can browse existing shared folders.

Studio uses the model name from the manifest and groups the files by role.
It prefers commands such as `llm_advance` and `*_epoch` when choosing an
entry point. For NemoChonk Nano adaptive MTP, it selects
`program/nc_epoch.loom` and `nc_epoch`. Click **Open command graph**.
Double-click a launch or use **Open kernel** in the inspector. For example,
`nc_packet_decode` opens in `program/kernel/nc_packet.loom`. **Back** returns
to the calling graph.

Studio looks for a local definition first, then searches files in the same
manifest program. In folders without program lists, it searches the project.
If several files define the same symbol, choose one in the dialog.
Browsing and linking need no weights or GPU. Studio can benchmark a kernel
and its dependencies across files. **Download program** still exports the
edited source file. **View linked source** shows the standalone benchmark.

## Try a kernel experiment

1. Select `qwen3.8-27b-hybrid` and `program/llm.loom`. Open **Kernel families**
   and search for `g_mv_q4_k_k5120_q8`. The matrix shows row counts and token
   groups. Open `g_mv_q4_k_k5120_t4_q8`. A symbol can suggest a family.
   Studio marks a match as verified only after comparing generator output
   with the installed definition.
2. Open **Algorithm** and expand **Integer dot products**. Select a token
   slot and an instruction to see the source and, where available, the
   generator helper. **Structure** shows the data flow. **Loom IR** shows
   the instructions in source order.
3. Choose **Edit variants**, change the row count from 16 to 8, then choose
   **Preview diff** and **Save variant**. **Working from** switches between
   the original and saved revisions. Choose **Edit Loom source** for a
   manual change. **Refresh history** picks up experiments saved through MCP.
4. Choose the `llm_dflash_warm` launch and four tokens. **Prepare pair**
   links both benchmark modules on the CPU. Review the argument sizes and
   supply overrides as needed. With exclusive GPU access, **Run on GPU**
   captures the original output, checks both versions against it and times
   them on identical synthetic inputs. A ratio above 1 means the candidate
   ran faster. This measures a single launch.
5. **Download program** applies the saved changes to a copy of the kernel's
   source file. **Download kernel** exports just the definition. Studio never
   overwrites the installed program. A change to the original file makes
   old variants read-only for comparison and program export.

To trace a workload, open the command graph for `llm_advance`, set **Tokens**
to 8 and open **Dispatch**. Search for `L45848` in this version of Qwen.
Compare the guard at 8 and 17 tokens. Studio evaluates nested conditions from
the program and supplied configuration. A condition that still needs runtime
data stays **unknown**. These decisions are static predictions.

## How variants work

Studio can emit individual MV, GEMM, gated delta-net and Flash2 kernels
and derive live-row copies. The inspector reports the pinned revision,
recovered parameters and any differences. Some kernels have no matching
emitter. You can edit their source if Studio can parse the full definition.
Model packages supply data only. Studio never runs their generator scripts.

Each save records a new variant, its parent, settings, source hashes and
diff under `var/variants/`. The default generator mode reapplies edits in
unchanged regions and reports conflicts. **Start from clean generator**
creates a separate experiment that drops those edits. The scope selector
can also update a base kernel and its live-row copy or apply a shared
guard edit across compatible copies. Check the affected definitions in the
preview. Studio checks the symbol, signature and basic structure. Use the
Loom compiler and representative workloads before adopting a change.

Results live in `var/comparisons/` and the underlying suites in `var/bench/`.
Set `LOOM_STUDIO_VAR` to keep experiments in a different state directory.

## What it does

**File overview.** The program graph connects a file to its commands.
Select a command to see its six most frequent callees and launch counts.
The inspector lists up to twelve under **Top callees**. Choose **Open
command graph** or pick a command in the sidebar to explore buffer flow.
**Kernel families** searches family and kernel names. **Source** opens
the read-only file in the main pane. Type a line number and press Enter to
jump there. Files without commands open in the kernel browser or, if they
have no kernels, in Source.

**Workspace.** The header buttons toggle each side panel. On narrow
screens they open drawers. Use the corners icon above the canvas to hide
both side panels. The zoom percentage resets the scale to 100%.

**Model graph.** Command programs (`command.def`) are parsed into launch
graphs. **All trivial constructs are folded**: nodes are kernel/command
launches ONLY — constants, buffer allocas, weight parameters and config
gets live on the nodes as annotations (`reads` with source launch, `writes`,
`weights`, `gridDesc` with resolved values like `@llm.tokens` / `5120`).
Edges are **buffer flow only**: last-writer → reader, derived from
per-kernel read/write analysis of
`buffer.view` → `view.load`/`vector.store` chains in the kernel device body.
No captions are drawn over the arrows; which buffer flows where is
available in the inspector (reads / writes / flow in / flow out).

**Grouping.** The IR uses nested `scf.if/else` chains for kernel-variant
selection, so two group kinds are detected (region-instance tracking makes
if/else branches distinguishable):
- **select 1 of N** (amber dashed): pairwise-exclusive launches at the same
  dependency level — alternatives where exactly one executes (variant
  selection trees).
- **parallel ×N / foreach <callee> ×N** (green dashed): co-executable units
  (select groups or single launches) at the same level with no dependency
  path between them — genuinely concurrent work. `command.concurrent`
  regions group as `concurrent ×N` (purple).

Levels are **per-cluster local** (longest path over intra-cluster flow
edges), so a layer renders as a compact left-to-right dataflow instead of
its global depth (~900) in the program. Clusters come from
`// ---- layer N` markers (64 layers in qwen3.8-27b `llm_advance`);
programs without markers fall back to sequential 250-launch chunks.
Click a cluster to expand it; drag to pan, wheel to zoom. Large data-flow graphs
open at a readable scale. **Fit graph** shows the entire graph.

**Identical layer types group together.** In the cluster grid, layers
whose launch sequence is identical — same callee + grid shape per node,
in source order — collapse into one green **×N identical layers** group
box (annotated with the shared type, e.g. `gated delta-net`). Clicking a
group lists its member layers as a grid; clicking a member opens its node
view, and `←` walks back group → grid. Grouping is honest: boundary and
variant layers (different quant configs, first/last layer) keep distinct
signatures and stay separate boxes. In `llm_advance` the 65 clusters
render as 14 boxes (8 groups: ×30, ×9, ×7, ×4, ×3, ×2, ×2, ×2 + 6
singletons).

**Kernel flow.** Double-click a launch (or pick from the kernel library) to
open the kernel's device-body view. It uses **drill-down navigation**: one
region level at a time with a breadcrumb (`kernel › if live › then ›
for c = [cstart to cC step cstride_u] › …`). Click a container box to zoom
into it; click breadcrumb segments to navigate back up. This avoids the
width/height compounding of recursively nested boxes — each level shows a
handful of elements instead of hundreds of ops.

**Function click-through.** `ƒ func.call` boxes open the callee's
`func.def` definition — double-click the box, or single-click it and use
the *open function* button in the inspector. Function views render like
kernel views (same folding, inline notation, closures) with the func's
params and return types in the inspector. Drilling builds a caller chain
in the breadcrumb (`kernel › func › func › …`); the back button walks
down it one level, and clicking a breadcrumb segment jumps straight to
that definition. Fresh entries (kernel library, graph double-click)
reset the chain.
- **fold trivial** (default on) hides constants, assume-annotations and
  terminators (`scf.yield`, `func.return` — they define no SSA values;
  region results belong to the opener statement) and reconnects edges
  through them to the nearest visible ancestor.
- **if-then-else is one box, never a click-through**: each `scf.if`
  renders as a single amber box that displays the **condition and
  results** in its header (`if greedy → chosen_token`), its closure, and
  the **then** (green) and **else** (rose) branch contents as compact
  rows — direct statements (`partial_view = buffer.view`,
  `bits = flags & 1`) and child containers (`▸ for c = [lane to chunks
  … · 22 ops`), capped at 5 rows per branch with a `+N more` overflow
  row. Branch contents are visible without clicking; rows are clickable
  (statement rows inspect, container rows drill in) and the box body
  opens the full if view. In that view both branches render directly
  under labeled dashed **section bands** (then above, else below, laid
  out independently) instead of click-through then/else boxes. Control
  openers are absorbed into their container boxes; openers inside
  unrolled-run copies render as dashed markers that jump to the
  structure. if/then/else containers are never flattened (unlike other
  small regions).
- **inline trivial regions**: non-if containers with ≤3 (visible)
  descendant statements are flattened into the parent view instead of
  rendered as clickable boxes.
- **foreach ×N groups**: sibling regions with identical structural
  signatures (op sequence + depth + arity, names normalized away) collapse
  into one box with clickable member rows — e.g. `g_gdn_conv`'s 4 unrolled
  channel blocks (3 byte-identical + 1 boundary variant) become one
  `foreach ×4` box. Detected groups are honest: non-isomorphic siblings
  (like the boundary channel) stay separate.
- Edges are drawn at two levels: statement-level inside the current
  container, and unit-level between container boxes (aggregated). All
  edges have arrowheads; no captions are drawn over the arrows.
- **Loop-carried back-edges**: a `scf.for` body's `scf.yield` feeds the
  next iteration's iter-arg; since yields define no SSA edge of their own,
  the back-edge (yielded value's producer → the `scf.for` opener) is
  synthesized and drawn **dashed amber**.
  It is excluded from level computation (feedback, not feed-forward).
- **Unrolled-run factorization** ("factor ×N", default on): contiguous
  runs of direct statements that repeat N times with the same structure
  modulo SSA renaming collapse into one **violet dashed box**. When the
  copies differ by a constant series forming an arithmetic progression —
  e.g. constants `0..n-1` or `1..n` — the box is labeled
  **`for i in range(a, b)`** (a `for ... in range(...)` loop); other runs
  are labeled `×N unrolled copies`. Clicking drills into copy 0 (the
  other copies are renamings; the breadcrumb notes which copy is shown).
  Verification is strict: in-run definitions must correspond positionally,
  block args must be identical, and constant variation is only accepted
  when it forms one clean progression — unrelated constants (e.g.
  geometric series like 16, 8, 4, 2, 1, or descending per-head parameters
  like 33, 30, 27) never group. Runs nest: drilling into a run can reveal
  further sub-runs.
- **Loop-carried recurrences** (unrolled `scf.for … iter_args` patterns):
  when copy *m* consumes copy *m−1*'s result at a consistent operand
  position while copy 0 consumes an external init value, the run is a
  carried recurrence and is labeled **`for i in range(a, b) carrying x,
  y`** (or `×N copies carrying x, y` when no constant series gives the
  index values). Carried runs need ≥3 copies, and intermediate carried
  values must not escape the run (only the last copy's value may be used
  outside) — so plain dependency chains and butterfly shuffle pairs never
  group. Examples: `g_head_mv_t16_q8`'s 48-statement select chain becomes
  `for i in range(0, 16) carrying wl, ws`; the attention kernel's
  online-softmax body collapses its `mx` max-reduction and `la`/`aa`
  accumulation chains into `×16 copies carrying mx` and
  `×16 copies carrying la, aa`; gemm k-step bodies become
  `for i in range(0, 64, 16) carrying m0r0c0, …`.
  Example: `g_mv_q4_k_k5120_t16_q8` goes from 115 rendered root units to
  51 (its 16-copy token prologue becomes `for i in range(0, 16)`) and its
  427-statement loop body to 21 units (a `×16` q-block run plus the
  butterfly reduction split into `×8`/`×4`/`×2` stage runs).
- Container boxes show op counts; stmt boxes are colored by op kind
  (repack/load/store/vector/control/geometry) with **white** for neutral
  kinds (scalar/index/buffer/other) and **violet `ƒ @callee`** for
  `func.call`.
- **Op boxes are a small table**: top row = result variable name (no `%`)
  in the left column and its type in the right column (divided by a
  vertical rule); bottom row = the operation, under a horizontal rule.
  Ops without results leave the top row empty. No muted grays — names are
  near-white, types light blue, operations bold white (dark variants on
  white boxes).
- **Simple arithmetic renders as inlined expressions**: binary
  index/scalar arithmetic (`add sub mul div rem scale`, float and int
  variants, bitwise `& | ^`) shows as an expression in the op row —
  `((x1 + x2) / x3) * x4` — instead of one block per operator. Single-use
  chains merge into one expression tree (a child inlines only when its
  result has exactly one use in the whole graph and its user is arithmetic
  in the same view, so multi-use values and cross-context flows stay
  separate boxes). Folded constants show as literals (`lane + 32`,
  `true & (bb1 ^ true)`), the box widens with the expression (capped),
  and clicking it lists the merged chain's source lines in the inspector
  with the chain's line range highlighted. Vector/SIMD ops, comparisons,
  min/max keep block notation (comparisons and selects have their own
  inline forms, below).
- **Common ops render in inline notation** (blue op text, distinct from
  the green of arithmetic expressions): subscript ops show as
  `info_view[token, 0]` / `q[0]` (indices parsed from the statement text,
  so literal indices are preserved); stores show as `view[i] = value`;
  comparisons as infix expressions — `arm16 != 0`, `mr_sec0 < 33`
  (`index.cmp`, `scalar.cmpi`, `scalar.cmpf`; `eq/ne/ult/ule/ugt/uge`
  and signed/ordered float variants map to `== != < <= > >=`, folded
  constants show as literals); selects as ternaries `c ? a : b`;
  casts as C-style `(index)mr_cb`; selects as ternaries `c ? a : b`;
  zero-operand queries as `workgroup.id<x>`, `subgroup.lane.id`;
  constants as bare literals (`1`, `256`); and vector/reduce/call ops as
  function calls — `dot4i<s8s8>(a, b, 0)`, `@callee(args)`. Everything
  else keeps the block notation.
- **Every context shows its closure** — the input variables its operations
  need from outside: container boxes and `foreach` groups list them in
  green (`in: …`, wrapped to two lines with a `+N` overflow count), and a
  bar under the breadcrumb shows the closure of the context you are
  currently inside. Refs defined by folded-away nodes (constants,
  assumes) resolve through to their nearest visible ancestor or block
  arg, so the list names real inputs. The launch-config prologue and the
  device body are treated as separate SSA scopes (the body re-defines
  names like `%c256`).

### Benchmark a module

Studio uses `loom-link` from `LOOM_VENV` (default `~/loom/.venv`). It links
the selected kernels and their dependencies from the same manifest program.
In a folder without a manifest, it follows references between Loom files.
Resolve ambiguous definitions before benchmarking. Studio reads `.loom`
sources and does not compile C++ inputs or load model weights.

**Try a NemoChonk launch**

1. Open `program/nc_epoch.loom`, choose `nc_lin_q8_0_relu2_f16` and set
   **Tokens** to 4. Select `nc_relu_sqr_clamp16_inplace` at line 292 and
   click **Add to benchmark**. You can also Shift-click launches in the
   expanded graph or **Dispatch**, or use the checkboxes in **Dispatch**.
   The **Benchmark** tab shows the selection count. Shift-click again to
   remove a launch.
2. Open **Benchmark**, give the suite a new name and choose **Capture
   reference results**. Click **1. Prepare module**. Set `cols` to 4096
   and prepare again. Check the 65,536-byte buffer and **View linked source**.
   The kernel comes from `nc_hc.loom` and its helper from `nc_formats.loom`.
   Review the sizes even when Studio infers them. Missing inputs and known
   undersized buffers block execution.
3. Reserve the GPU through `hardware_queue` before **2. Run on GPU**. Release
   it as soon as the run ends. Capture saves the output of each independent
   launch on seeded synthetic inputs. Use a distinct suite name for each
   workload because capture replaces that suite's reference files.
4. Keep the suite and inputs, select **Verify and measure timing**, prepare
   again and run with a fresh GPU reservation. Studio checks exact output
   equality before timing. This checks repeatability against the capture.
   It measures each case separately, including dispatch overhead.
5. Click a suite in **History** to view the latest run. Studio stores the
   module, inputs, reference outputs and run records in `var/bench/<suite>/`.

**Run an existing benchmark**

Open a file containing `check.benchmark`, choose **Run benchmarks defined
in file**, then pick one benchmark or all of them. Prepare and run as above.
The file supplies its own expectations. No capture is needed. Studio skips
timing if checks fail or are missing. Use a `check.scenario` to measure a
complete command with dependent stages. To measure a single kernel inside
a child command, open that command and select the kernel. Benchmarks that
read or write external `check.file.*` data require a standalone run.

Runs execute under a `systemd-run --user --scope -p MemoryMax=8G` cap
(override: `LOOM_STUDIO_BENCH_MEMORY`).

### Workloads and roofline

Open **Benchmark → Workloads & roofline**. Studio uses the launches you
selected in the current command. With none selected, it offers the launch
you inspected. You can also choose a launch from **Sweep target**.

From the kernel editor, click **Sweep kernel**. Studio preselects the
caller you came from or the only known caller. If several callers match,
choose a file, command and line in **Sweep target**. Shift-clicking a
kernel in the library opens the same dialog. Sweeps use the original
definition and leave drafts and saved variants alone.

Enter the token counts. **Prepare sweep** checks the launch conditions,
links the kernels and lists the inputs without running the GPU. Fill missing
arguments, then prepare again. **Vary** can also sweep a kernel argument or
configuration value at the current token count. Studio skips inactive sites.
If you explicitly choose isolation it can test an unresolved branch, but this
doesn't establish whether the program would have taken it.

For the NemoChonk launch above, use `nc.linear_mode=0`, `nc.decode_mode=0`,
`cols=4096`. Try 1, 4, 16, 64, 256 and 1024 tokens. Each selected site runs
independently. To measure a dependent fragment, open its `check.scenario`
benchmark and use its authored configurations and trials.

Review the **bytes per operation**. Studio estimates one pass per access
direction over each dense view. This is logical traffic. Cache reuse,
indirect reads and multiple passes can change physical traffic. Override the
estimate when needed. Supply total FP32 arithmetic work per operation to
plot throughput against FLOPs per byte. Count FMA as two. Leave work blank
when unknown or when a different instruction class dominates. Studio labels
one-sided estimates and omits the ratio when both counts are missing.

Reserve the GPU before **Calibrate & run on GPU**. Release it when the run
finishes. The local calibration checks a 64 MiB copy (128 MiB of traffic),
eight independent FP32 FMA chains and a one-word dispatch. Synthetic cases
must match a fresh capture. Authored cases must pass their expectations.
The SDK measures host submission through queue completion per operation
using `dispatch_complete`, four warmup iterations and at most 256 batches.
Batch 1 measures isolated latency. Larger batches amortize submission.
The input pool targets 128 MiB, subject to batch size. A separately
instrumented replay gives device timing when available.

The reference time is the maximum of tiny dispatch time, bytes divided by
copy bandwidth and FP32 work divided by the FMA rate. **p50 / ref** compares
median measured time with that reference. A ratio of 1.25 means matching the
reference would cut elapsed time by 20%. Real kernels may need other work
such as reductions or transcendental functions. Ratios are estimates.
If a workload beats the reference, review the work counts and cache behavior.
Select a row for the individual limits, input pool, replay and timing warnings.
Find saved results under **Last sweep** or in `var/roofline/<id>/`.

**Assistant.** Open the panel and select a connected MCP client. On a
LAN browser, ask the client to call `assistant_pair`, then enter its
single-use code. Click **Preview** to check the selected code and
measurements, or uncheck **Include selection** to omit them. Send your
question while the client listens or queue it for up to an hour.
For an agent that works through a terminal, run
`python3 server/assistant_client.py --name my-agent` to renew idle waits
and listen again after each reply. Select **Remember this browser for 7 days**
when pairing with a keyed client to stay paired across restarts.

Studio uses MCP sampling when the client supports it. Otherwise the agent
can read your question and respond through `assistant_reply`. The client
controls model access. The panel no longer sends chat requests directly
to providers. See [Answer questions from Studio](MCP.md#answer-questions-from-studio).

## Layout

```
server/
  ir_parser.py    .loom text parser (tolerant; loom-compile stays the authority)
  graph.py        graph models: command graphs, kernel SSA graphs, summaries
  analysis.py     specialization parameters, dispatch guards and operation groups
  generation.py   adapter for pinned emitters in starter/
  variants.py     previews, immutable experiments and program export
  mcp_server.py   stdio and Streamable HTTP tools
  modules.py      project inputs, launch sites and loom-link invocation
  bench.py        check cases, scenarios and loom-test/loom-benchmark runs
  roofline.py     workload planning, calibration, timing and stored estimates
  calibration.loom  checked copy, FP32 and tiny dispatch kernels
  assistant.py    selected program context and bounded chat history
  questions.py    pending questions, client presence and browser grants
  assistant_client.py  local MCP listener for agents using a terminal
  mcp_questions.py  per-connection listening, sampling and replies
  app.py          stdlib HTTP server (JSON API + static)
static/           frontend (index.html, app.js, workspace.js, assistant.js, graph.js, style.css)
tests/            parser unit tests + headless smoke scripts
var/              runtime state (bench suites, goldens, runs, logs) — gitignored
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/packages` | discoverable model packages |
| `GET /api/folders?path=` | browse directories on the Studio host |
| `POST /api/projects` | register an absolute project root from localhost with JSON and the `X-Studio-Project: add` header |
| `GET /api/files?root=` | files, roles, entry command and manifest warnings |
| `GET /api/summary?file=&root=` | file summary and external definitions when given a project root |
| `GET /api/graph?file=&command=&root=` | command graph with library buffer access when given a project root |
| `GET /api/kernel?file=&name=` | kernel device-body SSA graph |
| `GET /api/dispatch?file=&command=&tokens=` | launch decisions, guards and unresolved inputs |
| `GET /api/generation?file=&name=` | parameters, provenance, callers, variants and results |
| `POST /api/variant/preview`, `POST /api/variant/save` | review or save a change |
| `GET /api/variant?file=&id=`, `GET /api/variant/export?file=&id=` | read a variant or download a patched program |
| `POST /api/variant/compare`, `GET /api/comparisons?file=` | prepare or run a pair and inspect history |
| `GET /api/selection`, `POST /api/selection` | latest local browser selection |
| `GET /api/mcp`, `POST /api/assistant/context` | client setup and selection context |
| `GET /api/source?file=&start=&end=` | source lines |
| `POST /api/bench/prepare` | link selected launches or existing benchmarks |
| `POST /api/bench/run` | execute capture, verify or authored suite |
| `GET /api/bench/result?suite=&runId=` | read a stored run with timings and linked sources |
| `GET /api/bench/goldens` | suites, goldens, run history |
| `POST /api/roofline/prepare` | stage a single-use sweep on the CPU |
| `POST /api/roofline/run` | calibrate and measure a prepared sweep |
| `GET /api/roofline?file=` | list saved sweeps, optionally for one file |
| `GET /api/roofline?id=` | read a running or saved sweep |
| `GET /api/assistant/clients` | available MCP clients and listening state |
| `POST /api/assistant/pair`, `POST /api/assistant/unpair` | pair a LAN tab with one client or revoke access |
| `POST /api/assistant/chat`, `POST /api/assistant/turn` | send, check or cancel a question |

Studio reads Loom sources under registered project folders, `var/` and
`LOOM_STUDIO_ROOTS`. By default it searches the bundled examples,
`~/loom/library/{model,motif}` and the `models` and `docs/examples`
directories under `LOOM_SOURCE` (defaults to `../hrx-system/loom`).
Set `LOOM_STUDIO_ROOTS` to a colon-separated list to replace these defaults.

## Tests

Set `LOOM_SOURCE` to a Loom source tree with the guide examples and the
Qwen hybrid program, and `LOOM_STUDIO_NEMO` to a NemoChonk release for the
optional integration tests. Unit test discovery skips missing fixtures.

```bash
python3 -m unittest discover -s tests -v    # CPU, Qwen fixture for integration checks
python3 tests/test_mcp.py --sdk             # optional Python MCP SDK, loopback and stdio
node tests/sweep_selection.cjs             # CPU, playwright-core, Chrome and Studio with NemoChonk
bash tests/smoke.sh                         # needs running Studio and exclusive GPU access
```

Headless drivers: open `/#smoke` (full UI smoke), `/#view-clusters`,
`/#view-nodes`, `/#view-kernel[=<name>][~<box text>~…]` (open any kernel,
optionally clicking into container boxes by label text), `/#view-gdn[0-3]`
(g_gdn_conv drill-down stops), `/#view-func` (func.call click-through:
kernel→func via inspector button, func→func→func via double-click, back
navigation), `/#view-bench` (full bench flow through
the UI); results land in `#smokeResult`.

## Known limits

- Flow edges are a may-flow approximation: written in one branch, read
  after the join — edges are drawn unless the writer/reader are in
  exclusive if/else branches. Mutually exclusive conditions across
  *different* ifs are not detected statically.
- Parallel groups mean "no data dependency + co-executable", not a claim
  about the runtime scheduler (command programs are serial schedules
  unless `command.concurrent`).
- Select/parallel grouping is greedy over source order; pathological
  branch structures may partition differently than a human would.
- Bench harness materializes buffers as byte tensors with user-set sizes;
  kernels needing structured inputs (weights via `command.parameter`,
  metadata buffers with specific content) need manual harness authoring —
  the prepare output marks unsupported arg types.
- Native AIE2P dialect files (`resident_ffn.loom`) are detected but not
  parsed.
- One `check.case` per selected launch; buffer chaining between selected
  launches is not modeled yet.
