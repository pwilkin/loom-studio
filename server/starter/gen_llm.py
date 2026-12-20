# Adapted from loom-fun/loom-skills f9849344. See LICENSE and README.md.
from .formats import FMT, SB  # noqa: E402  bytes / values per block of each decoded format


def row_bytes(fmt, k):
    return k // SB[fmt] * FMT[fmt]


def iq_decode(fmt, wi, w, ok, o, within):
    """ACT_Q8 weight side: integer codes %wq{wi} (+ scale %sc{wi}, and %mn{wi}: Q4_K/Q5_K minimum, Q6_K second
    half scale) of the lane's 32-value group, once per row."""
    two = fmt != "q8_0"
    rt = "vector<32xi8>, f32, f32" if two else "vector<32xi8>, f32"
    return (f"""    %wq{wi}, %sc{wi}""" + (f", %mn{wi}" if two else "") + f""" = scf.if {ok} -> ({rt}) {{
      %v, %a""" + (", %b" if two else "") + f""" = func.call @g_{fmt}_icodes(%{w}, {o}, {within}) : (buffer, offset, index) -> ({rt})
      scf.yield %v, %a""" + (", %b" if two else "") + f""" : {rt}
    }} else {{
      scf.yield %zero32i8, %zero_f""" + (", %zero_f" if two else "") + f""" : {rt}
    }}""" + "".join(f"\n    %wk{wi}_{k} = vector.slice %wq{wi}[{4 * k}] : vector<32xi8> -> vector<4xi8>" for k in range(8)))


def iq_dot(fmt, wi, j, out):
    """ACT_Q8: this lane's contribution of weight group %wq{wi} to token j (int8 codes %q{j}, scale %da{j},
    code sum %xs{j}), as llama.cpp's vec_dot_*_q8_1: an exact integer dot (eight accumulating dot4 steps), then
    F32 scaling."""
    def chain(k0, k1, name):
        t, acc = [], "%zero1i"
        for k in range(k0, k1):
            t.append(f"""    %qk{j}_{k}_{wi}{name} = vector.slice %q{j}[{4 * k}] : vector<32xi8> -> vector<4xi8>
    %ac{j}_{k}_{wi}{name} = vector.dot4i<s8s8> %wk{wi}_{k}, %qk{j}_{k}_{wi}{name}, {acc} : vector<4xi8>, vector<4xi8>, vector<1xi32>""")
            acc = f"%ac{j}_{k}_{wi}{name}"
        t.append(f"    %ie{wi}_{j}{name} = vector.extract {acc}[0] : vector<1xi32> -> i32")
        return t, f"%ie{wi}_{j}{name}"
    if fmt == "q6_k":
        t0, ilo = chain(0, 4, "l"); t1, ihi = chain(4, 8, "h")
        t = t0 + t1
        t.append(f"""    %flo{wi}_{j} = scalar.sitofp {ilo} : i32 to f32
    %fhi{wi}_{j} = scalar.sitofp {ihi} : i32 to f32
    %plo{wi}_{j} = scalar.mulf %flo{wi}_{j}, %sc{wi} : f32
    %pq{wi}_{j} = scalar.fmaf %fhi{wi}_{j}, %mn{wi}, %plo{wi}_{j} : f32
    {out} = scalar.mulf %pq{wi}_{j}, %da{j} : f32""")
        return "\n".join(t)
    t, di = chain(0, 8, "")
    t.append(f"    %df{wi}_{j} = scalar.sitofp {di} : i32 to f32")
    if fmt == "q8_0":
        t.append(f"""    %wd{wi}_{j} = scalar.mulf %sc{wi}, %da{j} : f32
    {out} = scalar.mulf %wd{wi}_{j}, %df{wi}_{j} : f32""")
    else:
        t.append(f"""    %pd{wi}_{j} = scalar.mulf %df{wi}_{j}, %sc{wi} : f32
    %pm{wi}_{j} = scalar.mulf %xs{j}, %mn{wi} : f32
    %pq{wi}_{j} = scalar.subf %pd{wi}_{j}, %pm{wi}_{j} : f32
    {out} = scalar.mulf %pq{wi}_{j}, %da{j} : f32""")
    return "\n".join(t)


def iq_load(j, ok, tok, groups, tokens="%tokens"):
    """ACT_Q8 activation side: token `tok`'s int8 codes, F16-rounded scale and code sum for this lane's group."""
    return f"""  %q{j}, %da{j}, %xs{j} = scf.if {ok} -> (vector<32xi8>, f32, f32) {{
    %tk{j} = index.assume {tok} [lt({tok}, {tokens})] : index
    %cw = vector.load %xq_view[%tk{j}, %g, %c0] : view<[{tokens}]x{groups}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw : vector<8xi32> to vector<32xi8>
    %mt = vector.load %xm_view[%tk{j}, %g, %c0] : view<[{tokens}]x{groups}x2xf32> -> vector<2xf32>
    %m0 = vector.extract %mt[0] : vector<2xf32> -> f32
    %m1 = vector.extract %mt[1] : vector<2xf32> -> f32
    scf.yield %cb, %m0, %m1 : vector<32xi8>, f32, f32
  }} else {{
    scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32
  }}"""


BFLY = (16, 8, 4, 2, 1)


def bfly_setup(TG):
    """Lane constants of bfly_store: bit d of the lane, the token whose wave sum this lane ends up holding (%bt_idx)
    and whether it stores it (%bt_st)."""
    t = ["", "  %bw32 = scalar.constant 32 : i32", "  %bc2 = index.constant 2 : index"]
    T, idx, st = TG, [], []
    for d in BFLY:
        t.append(f"""  %bd{d} = scalar.constant {d} : i32
  %bdi{d} = index.constant {d} : index
  %bq{d} = index.div %lane, %bdi{d} : index
  %br{d} = index.rem %bq{d}, %bc2 : index
  %bb{d} = index.cmp ne, %br{d}, %c0 : index""")
        if T > 1:
            T //= 2
            t.append(f"  %bh{d} = index.constant {T} : index\n  %bo{d} = scf.select %bb{d}, %bh{d}, %c0 : index")
            idx.append(f"%bo{d}")
        else:
            st.append(f"%bb{d}")
    acc = "%c0"
    for k, v in enumerate(idx):
        t.append(f"  %bi{k} = index.add {acc}, {v} : index"); acc = f"%bi{k}"
    t.append(f"  %bt_idx_v = index.add {acc}, %c0 : index\n  %bt_idx = index.assume %bt_idx_v [range(%bt_idx_v, 0, {TG - 1})] : index")
    t.append("  %bt_true = scalar.constant true : i1")
    acc = "%bt_true"
    for k, b in enumerate(st):
        t.append(f"  %bn{k} = scalar.xori {b}, %bt_true : i1\n  %bs{k} = scalar.andi {acc}, %bn{k} : i1"); acc = f"%bs{k}"
    t.append(f"  %bt_st = scalar.andi {acc}, %bt_true : i1")
    return "\n".join(t)


# BFLY_PERM: an int8 gate/up (swiglu) matvec of 8+ tokens has each lane hold token j ^ %bt_idx in slot j (bfly_slot),
# so every butterfly step keeps slots [0, h) and sends slots [h, 2h) without the two selects per pair (two weights
# per row: 60 of ~880 instructions per row at 16 tokens). The per-token pairing tree is unchanged, so results are
# bit-identical. Muse-Glimmer gate/up 6656x19968 t16: -3.5 % at 16 rows, -5.5 % with 32 (iq_r). Single-weight
# projections keep plain slots: the permuted activation loads are uncoalesced, and that cost more than the selects
# (down 19968x6656 t16 +9 %). MV_BFLY_PERM=0 turns it off.


def bfly_slot(j, TG, base, name, perm):
    """IR for %{name}: token index base + j, or base + (j ^ %bt_idx) with perm (BFLY_PERM)."""
    if not perm or TG == 1:
        return f"  %tj{j}_off = index.constant {j} : index\n  %{name} = index.add {base}, %tj{j}_off : index"
    return (("  %bt_i32 = index.cast %bt_idx : index to i32\n" if j == 0 else "")
            + f"  %{name}_c = scalar.constant {j} : i32\n  %{name}_x = scalar.xori %{name}_c, %bt_i32 : i32\n"
            f"  %{name}_o = index.cast %{name}_x : i32 to index\n  %{name} = index.add {base}, %{name}_o : index")


def bfly_store(vals, p, store, presorted=False):
    """Wave sums of the lanes' per-token partials `vals` (TG of them), stored by store(value): a recursive-halving
    butterfly (each step a lane keeps half of its tokens and adds its xor-partner's half) while several tokens remain,
    then plain xor steps. Every token's sum is the same xor-16/8/4/2/1 pairing tree for any TG (and for TG = 1), so
    multi-token variants round exactly like the 1-token kernel, with ~TG + 5 shuffles instead of 5 TG."""
    t, T = [], len(vals)
    for d in BFLY:
        if T > 1 and presorted:
            h = T // 2
            nv = []
            for i in range(h):
                q = f"%{p}_{d}_{i}"
                t.append(f"""    {q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[i + h]}, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {vals[i]}, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
        elif T > 1:
            h = T // 2
            nv = []
            for i in range(h):
                lo, hi, q = vals[i], vals[i + h], f"%{p}_{d}_{i}"
                t.append(f"""    {q}s = scf.select %bb{d}, {lo}, {hi} : f32
    {q}k = scf.select %bb{d}, {hi}, {lo} : f32
    {q}r, {q}u = kernel.subgroup.shuffle<xor> {q}s, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {q}k, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
        else:
            q = f"%{p}_{d}"
            t.append(f"""    {q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[0]}, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {vals[0]}, {q}r : f32""")
            vals = [q]
    t.append(f"    scf.if %bt_st {{\n      {store(vals[0])}\n    }}")
    return "\n".join(t)


def mv(fmt, K, R=16, TG=1, swiglu=False, suffix="", iq=False, pair=False,
       chunk=16, perm=True, regions=None):
    """Decode matrix-vector: a workgroup covers one K row with one lane per
    32-value group (lanes = groups rounded up to a wave), R output rows and TG
    tokens. Each lane keeps its x group for the TG tokens in registers and
    decodes each weight group once for all of them, so weights stream once per
    token group and activations once per workgroup. Waves reduce with shuffles;
    one barrier folds the wave partials.
    pair (int8 only): two same-shape weights of one input (attention q + gate, k + v) in one launch, y = x W^T and
    y2 = x W2^T, each row rounded exactly as the single-weight kernel rounds it (see PAIR_PROJ)."""
    groups = K // 32
    assert not pair or (iq and not swiglu and groups <= 1024)
    if groups > 1024:
        return mv_wide(fmt, K, R, TG, swiglu, suffix)
    lanes = (groups + 31) // 32 * 32
    waves = lanes // 32
    rb = row_bytes(fmt, K)
    nw = 2 if swiglu or pair else 1
    name = f"g_mv_{fmt}_k{K}" + ("_swiglu" if swiglu else "_pair" if pair else "") + (f"_t{TG}" if TG > 1 else "") + ("_q8" if iq else "") + suffix
    # int8 variants above MV_CHUNK tokens run the token chunks one after another in the workgroup: registers stay at
    # the chunk's level and later chunks re-read this workgroup's weight rows from cache, not DRAM.
    CHK = min(TG, chunk) if iq else TG   # chunks of 8 measured no faster
    NCH = TG // CHK
    assert NCH * CHK == TG
    PERM = iq and nw == 2 and perm and CHK >= 8
    wargs = "%w: buffer, %w2: buffer" if nw == 2 else "%w: buffer"
    yargs = "%y: buffer, %y2: buffer" if pair else "%y: buffer"
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %row_groups = index.div %n, %rows_per : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, {wargs}, {yargs}) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<y> : index
  %tgroup_id = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %cW = index.constant {waves} : index
  %groups = index.constant {groups} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
""" + (f"""
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x32xf32>""" if not iq else f"""
  %xq_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x8xi32>
  %xm_k = index.constant {K} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %x[%xm_off] : buffer -> view<[%tokens]x{groups}x2xf32>""") + f"""
  %row_base = index.mul %group_id, %rows_per : index
  %token0 = index.mul %tgroup_id, %tg : index
  %ok = index.cmp ult, %workitem, %groups : index
  %g_last = index.constant {groups - 1} : index
  %g_c = index.min %workitem, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {groups - 1})] : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset""" + ("""
  %zero_i = scalar.constant 0 : i32
  %zero8i = vector.splati 0 : vector<8xi32>
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>""" + bfly_setup(CHK) if iq else "")]
    PV = f"""  %part_bytes = index.constant {waves * R * TG * nw * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}x{TG}xf32>
  %first = index.cmp eq, %lane, %c0 : index"""
    if NCH > 1:
        L.append(PV + f"""
  %nch = index.constant {NCH} : index
  %chk = index.constant {CHK} : index
  scf.for %ch = [%c0 to %nch step %c1] {{
  %chb = index.mul %ch, %chk : index
  %chbase = index.add %token0, %chb : index""")
    else:
        L.append("  %chb = index.constant 0 : index\n  %chbase = index.add %token0, %chb : index")
    for j in range(CHK):
        L.append((f"""  %tj{j}_off = index.constant {j} : index
  %tok{j}_raw = index.add %chbase, %tj{j}_off : index
  %live{j} = index.cmp ult, %tok{j}_raw, %tokens : index
  %use{j} = scalar.andi %live{j}, %ok : i1
  %x{j} = scf.if %use{j} -> (vector<32xf32>) {{
    %tk{j} = index.assume %tok{j}_raw [lt(%tok{j}_raw, %tokens)] : index
    %v = vector.load %x_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %xs{j} = vector.reduce<addf> %x{j}, %zero_f : vector<32xf32>, f32""" if not iq else bfly_slot(j, CHK, "%token0", f"tok{j}_raw", PERM) + f"""
  %live{j} = index.cmp ult, %tok{j}_raw, %tokens : index
  %use{j} = scalar.andi %live{j}, %ok : i1
  %q{j}, %da{j}, %xs{j} = scf.if %use{j} -> (vector<32xi8>, f32, f32) {{
    %tk{j} = index.assume %tok{j}_raw [lt(%tok{j}_raw, %tokens)] : index
    %cw = vector.load %xq_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw : vector<8xi32> to vector<32xi8>
    %mt = vector.load %xm_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x2xf32> -> vector<2xf32>
    %m0 = vector.extract %mt[0] : vector<2xf32> -> f32
    %m1 = vector.extract %mt[1] : vector<2xf32> -> f32
    scf.yield %cb, %m0, %m1 : vector<32xi8>, f32, f32
  }} else {{
    scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32
  }}"""))
    L.append(("" if NCH > 1 else PV + "\n") + (f"""  %bt_sv = index.add %bt_idx, %chb : index
  %bt_store = index.assume %bt_sv [range(%bt_sv, 0, {TG - 1})] : index
""" if iq else "") + f"""  scf.for %r = [%c0 to %rows_per step %c1] {{
    %row_value = index.add %row_base, %r : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index
    %o = index.add %ro, %ba : offset""")
    def mapped(fragment, helper, **indices):
        if regions is not None:
            # L begins with a newline removed before returning the kernel.
            # Each joined fragment adds exactly one separator newline.
            first = sum(part.count("\n") + 1 for part in L)
            regions.setdefault(helper.__name__, []).append(
                dict(start=first, end=first + fragment.count("\n"), **indices))
        L.append(fragment)

    for wi, w in enumerate(["w", "w2"] if nw == 2 else ["w"]):
        if iq:
            # integer codes once per row; per token one dot4 contraction against the int8 activations
            mapped(iq_decode(fmt, wi, w, "%ok", "%o", "%within"), iq_decode, weight=wi)
            for j in range(CHK):
                mapped(iq_dot(fmt, wi, j, f"%pa{wi}_{j}"), iq_dot, weight=wi, slot=j)
            mapped(bfly_store([f"%pa{wi}_{j}" for j in range(CHK)], f"b{wi}",
                              lambda v: f"view.store {v}, %pv[{wi}, %wave, %rb, %bt_store] : f32, view<{nw}x{waves}x{R}x{TG}xf32>", presorted=PERM),
                   bfly_store, weight=wi)
            continue
        if fmt == "q4_k":
            # codes once per row; per token scale * dot(codes, x) - minimum * sum(x)
            L.append(f"""    %wv{wi}, %sc{wi}, %mn{wi} = scf.if %ok -> (vector<32xf32>, f32, f32) {{
      %v, %a, %b = func.call @g_q4_k_codes(%{w}, %o, %within) : (buffer, offset, index) -> (vector<32xf32>, f32, f32)
      scf.yield %v, %a, %b : vector<32xf32>, f32, f32
    }} else {{
      scf.yield %zero32, %zero_f, %zero_f : vector<32xf32>, f32, f32
    }}""")
        else:
            L.append(f"""    %wv{wi} = scf.if %ok -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values(%{w}, %o, %within) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}""")
        for j in range(TG):
            if fmt == "q4_k":
                L.append(f"""    %qd{wi}_{j} = vector.dotf<reassoc|contract> %wv{wi}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %qm{wi}_{j} = scalar.mulf %mn{wi}, %xs{j} : f32
    %pa{wi}_{j} = scalar.fmaf %qd{wi}_{j}, %sc{wi}, %qm{wi}_{j} : f32""".replace("scalar.fmaf %qd", "scalar.fmaf %qd") .replace(f"%pa{wi}_{j} = scalar.fmaf %qd{wi}_{j}, %sc{wi}, %qm{wi}_{j} : f32", f"%qs{wi}_{j} = scalar.mulf %qd{wi}_{j}, %sc{wi} : f32\n    %pa{wi}_{j} = scalar.subf %qs{wi}_{j}, %qm{wi}_{j} : f32") + f"""
    %s{wi}_{j} = kernel.subgroup.reduce<addf> %pa{wi}_{j} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
                continue
            L.append(f"""    %pa{wi}_{j} = vector.dotf<reassoc|contract> %wv{wi}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %s{wi}_{j} = kernel.subgroup.reduce<addf> %pa{wi}_{j} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
    L.append("  }" + ("\n  }" if NCH > 1 else ""))
    L.append(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {R * TG} : index
  %lanes_step = index.constant {lanes} : index
  // R*TG outputs may exceed the lane count (one-wave rows): lanes stride over them.
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %wr = index.assume %wr0 [range(%wr0, 0, {R * TG - 1})] : index
    %rr_v = index.div %wr, %tg : index
    %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
    %jj_v = index.rem %wr, %tg : index
    %jj = index.assume %jj_v [range(%jj_v, 0, {TG - 1})] : index
    %tok_raw = index.add %token0, %jj : index
    %tok_live = index.cmp ult, %tok_raw, %tokens : index
    scf.if %tok_live {{""")
    for wi in range(nw):
        L.append(f"""      %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[{wi}, %bw, %rr, %jj] : view<{nw}x{waves}x{R}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}""")
    if swiglu:
        L.append("""      %silu = scalar.siluf<afn> %t0 : f32
      %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("      %value = scalar.addf %t0, %zero_f : f32")
    L.append("""      %out_row = index.add %row_base, %rr : index
      func.call @g_store_row(%y, %tokens, %n, %tok_raw, %out_row, %value, %accumulate) : (buffer, index, index, index, index, f32, i32)""")
    if pair:
        L.append("""      %value2 = scalar.addf %t1, %zero_f : f32
      func.call @g_store_row(%y2, %tokens, %n, %tok_raw, %out_row, %value2, %accumulate) : (buffer, index, index, index, index, f32, i32)""")
    L.append("""    }
  }
  kernel.return
}
""")
    return "\n".join(L)


def mv_wide(fmt, K, R=16, TG=1, swiglu=False, suffix=""):
    """mv() for K > 32768 (more 32-value groups than a 1024-lane workgroup has lanes; e.g. a DFlash drafter's
    feature projection over 5 taps of a 6656-wide model). Same name, launch shape and arguments as mv(); each
    lane accumulates GPL groups strided by 1024 per row and token, the waves reduce as in mv()."""
    groups = K // 32
    lanes, waves = 1024, 32
    GPL = (groups + lanes - 1) // lanes
    rb = row_bytes(fmt, K)
    nw = 2 if swiglu else 1
    name = f"g_mv_{fmt}_k{K}" + ("_swiglu" if swiglu else "") + (f"_t{TG}" if TG > 1 else "") + suffix
    wargs = "%w: buffer, %w2: buffer" if swiglu else "%w: buffer"
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %row_groups = index.div %n, %rows_per : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, {wargs}, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<y> : index
  %tgroup_id = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %cW = index.constant {waves} : index
  %groups = index.constant {groups} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x32xf32>
  %row_base = index.mul %group_id, %rows_per : index
  %token0 = index.mul %tgroup_id, %tg : index
  %g_last = index.constant {groups - 1} : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %part_bytes = index.constant {waves * R * TG * nw * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}x{TG}xf32>
  %first = index.cmp eq, %lane, %c0 : index"""]
    for p in range(GPL):
        L.append(f"""  %gs{p} = index.constant {p * lanes} : index
  %gi{p} = index.add %workitem, %gs{p} : index
  %ok{p} = index.cmp ult, %gi{p}, %groups : index
  %gc{p} = index.min %gi{p}, %g_last : index
  %g{p} = index.assume %gc{p} [range(%gc{p}, 0, {groups - 1})] : index
  %blk{p} = index.div %g{p}, %cgpb : index
  %within{p} = index.rem %g{p}, %cgpb : index
  %ba{p} = index.scale %blk{p}, %block_bytes : index, offset -> offset""")
    L.append(f"""  scf.for %r = [%c0 to %rows_per step %c1] {{
    %row_value = index.add %row_base, %r : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index""")
    for wi, w in enumerate(["w", "w2"] if swiglu else ["w"]):
        for p in range(GPL):
            L.append(f"""    %o{wi}_{p} = index.add %ro, %ba{p} : offset
    %wv{wi}_{p} = scf.if %ok{p} -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values(%{w}, %o{wi}_{p}, %within{p}) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}""")
        for j in range(TG):
            prev = "%zero_f"
            for p in range(GPL):
                # activations are re-read per row (L1/L2): caching GPL x TG groups in registers does not fit 1024 lanes
                L.append(f"""    %tj{wi}_{j}_{p} = index.constant {j} : index
    %tok{wi}_{j}_{p} = index.add %token0, %tj{wi}_{j}_{p} : index
    %live{wi}_{j}_{p} = index.cmp ult, %tok{wi}_{j}_{p}, %tokens : index
    %use{wi}_{j}_{p} = scalar.andi %live{wi}_{j}_{p}, %ok{p} : i1
    %pa{wi}_{j}_{p} = scf.if %use{wi}_{j}_{p} -> (f32) {{
      %tk = index.assume %tok{wi}_{j}_{p} [lt(%tok{wi}_{j}_{p}, %tokens)] : index
      %xv = vector.load %x_view[%tk, %g{p}, %c0] : view<[%tokens]x{groups}x32xf32> -> vector<32xf32>
      %d = vector.dotf<reassoc|contract> %wv{wi}_{p}, %xv, {prev} : vector<32xf32>, vector<32xf32>, f32
      scf.yield %d : f32
    }} else {{
      scf.yield {prev} : f32
    }}""")
                prev = f"%pa{wi}_{j}_{p}"
            L.append(f"""    %s{wi}_{j} = kernel.subgroup.reduce<addf> {prev} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
    L.append("  }")
    L.append(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {R * TG} : index
  %lanes_step = index.constant {lanes} : index
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %wr = index.assume %wr0 [range(%wr0, 0, {R * TG - 1})] : index
    %rr_v = index.div %wr, %tg : index
    %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
    %jj_v = index.rem %wr, %tg : index
    %jj = index.assume %jj_v [range(%jj_v, 0, {TG - 1})] : index
    %tok_raw = index.add %token0, %jj : index
    %tok_live = index.cmp ult, %tok_raw, %tokens : index
    scf.if %tok_live {{""")
    for wi in range(nw):
        L.append(f"""      %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[{wi}, %bw, %rr, %jj] : view<{nw}x{waves}x{R}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}""")
    if swiglu:
        L.append("""      %silu = scalar.siluf<afn> %t0 : f32
      %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("      %value = scalar.addf %t0, %zero_f : f32")
    L.append("""      %out_row = index.add %row_base, %rr : index
      func.call @g_store_row(%y, %tokens, %n, %tok_raw, %out_row, %value, %accumulate) : (buffer, index, index, index, index, f32, i32)
    }
  }
  kernel.return
}
""")
    return "\n".join(L)

import re  # noqa: E402
_TOKEN_ROW = re.compile(r"  %(\w+) = kernel\.workgroup\.id<x> : index\n  %(\w+) = index\.assume %\1 \[(?:range\(%\1, [^)]*\), )?lt\(%\1, %(\w+)\)\] : index\n")


def live_skip_kernel(text, name):
    m = _TOKEN_ROW.search(text)
    head, rest = text.split(" launch(", 1)
    params, body = rest.split(") {\n", 1)
    has_info = re.search(r"(^|, )%info: buffer", params) is not None
    info = "%info" if has_info else "%lv_info"
    if not has_info:
        params += ", %lv_info: buffer"
    assert body.count("kernel.return") == 1, name
    tok, rows = m.group(2), m.group(3)
    cut = body.index(m.group(0)) + len(m.group(0))
    guard = f"""  %lv_zero = index.constant 0 : offset
  %lv_view = buffer.view {info}[%lv_zero] : buffer -> view<[%{rows}]x4xi32>
  %lv_word = view.load %lv_view[%{tok}, 2] : view<[%{rows}]x4xi32> -> i32
  %lv_dead = scalar.constant 0 : i32
  %lv_live = scalar.cmpi ne, %lv_word, %lv_dead : i32
  scf.if %lv_live {{
"""
    els = ""
    if re.search(r"(^|, )%scales: buffer", params):
        els = f"""  }} else {{
    %lv_lane = kernel.workitem.id<x> : index
    %lv_c0 = index.constant 0 : index
    %lv_c1 = index.constant 1 : index
    %lv_first = index.cmp eq, %lv_lane, %lv_c0 : index
    scf.if %lv_first {{
      %lv_zf = scalar.constant 0.0 : f32
      %lv_s = buffer.view %scales[%lv_zero] : buffer -> view<[%{rows}]x2xf32>
      view.store %lv_zf, %lv_s[%{tok}, %lv_c0] : f32, view<[%{rows}]x2xf32>
      view.store %lv_zf, %lv_s[%{tok}, %lv_c1] : f32, view<[%{rows}]x2xf32>
    }}
"""
    end = body.rindex("  kernel.return\n}")
    body = body[:cut] + guard + body[cut:end] + els + "  }\n" + body[end:]
    head = head.replace(f'export("{name}") @{name}(', f'export("{name}_lv") @{name}_lv(')
    assert f"@{name}_lv(" in head, name
    return head + " launch(" + params + ") {\n" + body, has_info
