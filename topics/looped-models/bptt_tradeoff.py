# bptt_tradeoff.py
# Real pure-Python comparison of training looped Transformers:
# Part 1: Exact training activation memory (Full BPTT vs Truncated BPTT vs Checkpointing).
# Part 2: Real training on Looped 1x6 (Full BPTT vs Fixed-Depth Truncated BPTT failure
#         where prelude grad(W_in)=0 vs Huginn-style Randomized Depth + Truncated BPTT).
# Part 3: Test-time depth extrapolation (k=1..24) of Fixed vs Randomized depth training.
import copy
import math
import random
from stacked_vs_looped import (
    HopTransformer,
    MUL,
    SUM,
    make_distance_data,
    matvec,
    rms,
    rms_bwd,
    softmax,
)

BPV = 2  # 2 bytes per value (bfloat16 storage equivalent)


def count_cache_floats(caches):
    """Count exact scalar floats retained in saved activation frames."""
    total = 0
    for _b, H, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act in caches:
        for mat in (H, N1, Q, K, V, A, Ctx, H1, N2, Pre, Act):
            total += SUM(len(row) for row in mat)
        total += len(inv1) + len(inv2)
    return total


def fwd_bwd_trunc(m, adj, start, goal, label, loops, k_grad, grads=None, frozen_blocks=None):
    """Run `loops` passes, saving activations ONLY for the final `k_grad` passes."""
    d, d_ff = m.d, m.d_ff
    T = len(adj)
    inv_s = 1.0 / math.sqrt(d)
    raw = [[1.0 if i == start else 0.0, 1.0 if i == goal else 0.0, 1.0] for i in range(T)]
    H = [matvec(m.W_in, r) for r in raw]
    caches = []
    start_grad_pass = max(0, loops - k_grad)
    for p in range(loops):
        keep = (grads is not None) and (p >= start_grad_pass)
        blocks = m.blocks if (frozen_blocks is None or p >= start_grad_pass) else frozen_blocks
        for b in blocks:
            N1, inv1 = [], []
            for t in range(T):
                n, iv = rms(H[t], b.g1)
                N1.append(n)
                inv1.append(iv)
            Q = [matvec(b.Wq, n) for n in N1]
            K = [matvec(b.Wk, n) for n in N1]
            V = [matvec(b.Wv, n) for n in N1]
            A, Ctx = [], []
            for t in range(T):
                nbrs, qt = adj[t], Q[t]
                pr = softmax([SUM(map(MUL, qt, K[s])) * inv_s for s in nbrs])
                A.append(pr)
                ctx = [0.0] * d
                for ix, s in enumerate(nbrs):
                    pw, vs = pr[ix], V[s]
                    for j in range(d):
                        ctx[j] += pw * vs[j]
                Ctx.append(ctx)
            H1 = [[H[t][j] + matvec(b.Wo, Ctx[t])[j] for j in range(d)] for t in range(T)]
            N2, inv2, Pre, Act, H2 = [], [], [], [], []
            for t in range(T):
                n, iv = rms(H1[t], b.g2)
                N2.append(n)
                inv2.append(iv)
                pre = matvec(b.W1, n)
                act = [v if v > 0.0 else 0.0 for v in pre]
                ff = matvec(b.W2, act)
                Pre.append(pre)
                Act.append(act)
                H2.append([H1[t][j] + ff[j] for j in range(d)])
            if keep:
                caches.append((b, H, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act))
            H = H2
    gn, ginv = rms(H[goal], m.g_out)
    probs = softmax(matvec(m.W_out, gn))
    loss = -math.log(max(probs[label], 1e-12))
    saved_frames = len(caches)
    saved_floats = count_cache_floats(caches)
    if grads is None:
        return probs, loss, saved_frames, saved_floats
    dl = list(probs)
    dl[label] -= 1.0
    gWout = grads[id(m.W_out)]
    dgn = [0.0] * d
    for i in range(m.n_classes):
        g = dl[i]
        for j in range(d):
            gWout[i][j] += g * gn[j]
            dgn[j] += g * m.W_out[i][j]
    dg_node, dgout = rms_bwd(H[goal], m.g_out, ginv, dgn)
    gg = grads[id(m.g_out)]
    for j in range(d):
        gg[j] += dgout[j]
    dH = [[0.0] * d for _ in range(T)]
    dH[goal] = dg_node
    for b, H_in, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act in reversed(caches):
        gW2, gW1, gg2 = grads[id(b.W2)], grads[id(b.W1)], grads[id(b.g2)]
        gWo, gWq, gWk, gWv, gg1 = (
            grads[id(b.Wo)],
            grads[id(b.Wq)],
            grads[id(b.Wk)],
            grads[id(b.Wv)],
            grads[id(b.g1)],
        )
        dH1 = [list(v) for v in dH]
        for t in range(T):
            dh2 = dH[t]
            if not any(dh2):
                continue
            act, pre = Act[t], Pre[t]
            dact = [0.0] * d_ff
            for i in range(d):
                g = dh2[i]
                if g == 0.0:
                    continue
                gr, wr = gW2[i], b.W2[i]
                for j in range(d_ff):
                    gr[j] += g * act[j]
                    dact[j] += g * wr[j]
            dn2, n2t = [0.0] * d, N2[t]
            for i in range(d_ff):
                if pre[i] > 0.0:
                    dp = dact[i]
                    gr, wr = gW1[i], b.W1[i]
                    for j in range(d):
                        gr[j] += dp * n2t[j]
                        dn2[j] += dp * wr[j]
            dx_n, dg = rms_bwd(H1[t], b.g2, inv2[t], dn2)
            for j in range(d):
                gg2[j] += dg[j]
                dH1[t][j] += dx_n[j]
        dH_in = [list(v) for v in dH1]
        dQ = [[0.0] * d for _ in range(T)]
        dK = [[0.0] * d for _ in range(T)]
        dV = [[0.0] * d for _ in range(T)]
        for t in range(T):
            dh1 = dH1[t]
            if not any(dh1):
                continue
            ctxt, dctx = Ctx[t], [0.0] * d
            for i in range(d):
                g = dh1[i]
                if g == 0.0:
                    continue
                gr, wr = gWo[i], b.Wo[i]
                for j in range(d):
                    gr[j] += g * ctxt[j]
                    dctx[j] += g * wr[j]
            nbrs, pr = adj[t], A[t]
            dA = [0.0] * len(nbrs)
            for ix, s in enumerate(nbrs):
                pw, vs, dvs = pr[ix], V[s], dV[s]
                dp = 0.0
                for j in range(d):
                    dp += dctx[j] * vs[j]
                    dvs[j] += pw * dctx[j]
                dA[ix] = dp
            dot_a = SUM(pw * dp for pw, dp in zip(pr, dA))
            qt, dqt = Q[t], dQ[t]
            for ix, s in enumerate(nbrs):
                ds = pr[ix] * (dA[ix] - dot_a) * inv_s
                ks, dks = K[s], dK[s]
                for j in range(d):
                    dqt[j] += ds * ks[j]
                    dks[j] += ds * qt[j]
        for t in range(T):
            if not (any(dQ[t]) or any(dK[t]) or any(dV[t])):
                continue
            dn1, n1t = [0.0] * d, N1[t]
            for dP, gW, W in ((dQ[t], gWq, b.Wq), (dK[t], gWk, b.Wk), (dV[t], gWv, b.Wv)):
                for i in range(d):
                    g = dP[i]
                    if g == 0.0:
                        continue
                    gr, wr = gW[i], W[i]
                    for j in range(d):
                        gr[j] += g * n1t[j]
                        dn1[j] += g * wr[j]
            dx_n, dg = rms_bwd(H_in[t], b.g1, inv1[t], dn1)
            for j in range(d):
                gg1[j] += dg[j]
                dH_in[t][j] += dx_n[j]
        dH = dH_in
    if start_grad_pass == 0:
        gWin = grads[id(m.W_in)]
        for t in range(T):
            rt = raw[t]
            for i in range(d):
                g = dH[t][i]
                if g == 0.0:
                    continue
                for j in range(3):
                    gWin[i][j] += g * rt[j]
    return probs, loss, saved_frames, saved_floats


def verify_gradients():
    """Verify exact finite-difference gradients for Full BPTT (k_grad=4) & Truncated (k_grad=2)."""
    a, s, g, y = make_distance_data(6, 4, 4, seed=1)[0]
    eps = 1e-6
    errs = {}
    for label, loops, k_grad in (("full", 4, 4), ("trunc", 4, 2)):
        m = HopTransformer(6, d=4, d_ff=8, n_unique=1, n_loops=loops, seed=1)
        frozen = copy.deepcopy(m.blocks) if k_grad < loops else None
        params = m.all_params()
        grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
        fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, grads)
        max_err = 0.0
        for mat, p in params:
            if k_grad < loops and p is m.W_in:
                # Truncated before pass 0 -> W_in gradient must be identically 0.0
                max_err = max(max_err, max(abs(v) for row in grads[id(p)] for v in row))
                continue
            gr = grads[id(p)]
            if mat:
                for i in range(len(p)):
                    for j in range(len(p[i])):
                        orig = p[i][j]
                        p[i][j] = orig + eps
                        _, lp, _, _ = fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, None, frozen)
                        p[i][j] = orig - eps
                        _, lm, _, _ = fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, None, frozen)
                        p[i][j] = orig
                        max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[i][j]))
            else:
                for j in range(len(p)):
                    orig = p[j]
                    p[j] = orig + eps
                    _, lp, _, _ = fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, None, frozen)
                    p[j] = orig - eps
                    _, lm, _, _ = fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, None, frozen)
                    p[j] = orig
                    max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[j]))
        errs[label] = max_err
    return errs["full"], errs["trunc"]


def train_bptt(tr, loops_choices, k_grad, steps=450, bs=12, lr=0.012, seed=7):
    m = HopTransformer(6, d=8, d_ff=16, n_unique=1, n_loops=max(loops_choices), seed=seed)
    params = m.all_params()
    ms = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
    vs = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
    rng = random.Random(seed + 101)
    win_gn_sum = blk_gn_sum = 0.0
    max_frames = max_floats = 0
    for step in range(1, steps + 1):
        grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
        loops = loops_choices[rng.randrange(len(loops_choices))]
        for _ in range(bs):
            a, s, g, y = tr[rng.randrange(len(tr))]
            _, _, sf, fl = fwd_bwd_trunc(m, a, s, g, y, loops, k_grad, grads)
            max_frames = max(max_frames, sf)
            max_floats = max(max_floats, fl)
        win_gn_sum += math.sqrt(SUM((v / bs) ** 2 for r in grads[id(m.W_in)] for v in r))
        blk_gn_sum += math.sqrt(
            SUM(
                SUM((v / bs) ** 2 for r in grads[id(p)] for v in r)
                if mat
                else SUM((v / bs) ** 2 for v in grads[id(p)])
                for mat, p in m.blocks[0].params()
            )
        )
        gn2 = SUM(
            SUM((v / bs) ** 2 for r in grads[id(p)] for v in r)
            if mat
            else SUM((v / bs) ** 2 for v in grads[id(p)])
            for mat, p in params
        )
        sc = min(1.0, 1.0 / (math.sqrt(gn2) + 1e-8))
        bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
        clr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for mat, p in params:
            pid = id(p)
            gr, m_s, v_s = grads[pid], ms[pid], vs[pid]
            if mat:
                for i in range(len(p)):
                    pi, gi, mi, vi = p[i], gr[i], m_s[i], v_s[i]
                    for j in range(len(pi)):
                        gv = (gi[j] / bs) * sc
                        mi[j] = 0.9 * mi[j] + 0.1 * gv
                        vi[j] = 0.999 * vi[j] + 0.001 * gv * gv
                        pi[j] -= clr * (mi[j] / bc1) / (math.sqrt(vi[j] / bc2) + 1e-8)
            else:
                for j in range(len(p)):
                    gv = (gr[j] / bs) * sc
                    m_s[j] = 0.9 * m_s[j] + 0.1 * gv
                    v_s[j] = 0.999 * v_s[j] + 0.001 * gv * gv
                    p[j] -= clr * (m_s[j] / bc1) / (math.sqrt(v_s[j] / bc2) + 1e-8)
    return m, max_frames, max_floats, win_gn_sum / steps, blk_gn_sum / steps


def eval_at(m, te, k):
    ok = 0
    loss = 0.0
    for a, s, g, y in te:
        pr, l, _, _ = fwd_bwd_trunc(m, a, s, g, y, k, 0, None)
        loss += l
        if max(range(6), key=lambda i: pr[i]) == y:
            ok += 1
    return 100.0 * ok / len(te), loss / len(te)


if __name__ == "__main__":
    ef, et = verify_gradients()
    print(f"Grad check max_err: full={ef:.2e} | trunc(k_grad=2)={et:.2e}", flush=True)

    print("\n=== PART 1: TRAINING ACTIVATION MEMORY (2 pre + 6 core x R + 2 coda, d=2048, seq=4K, BF16) ===")
    D, KV_H, HD, FFN, SEQ = 2048, 8, 64, 5504, 4096
    GB = 1_000_000_000
    # Saved per-layer activations: H, N1, Q, K, V, Ctx, H1, N2, SwiGLU(gate, up, act)
    vals_per_tok_layer = 6 * D + 2 * (KV_H * HD) + 3 * FFN  # 29,824 vals/tok/layer
    layer_gb = vals_per_tok_layer * SEQ * BPV / GB          # 0.2443 GB/layer
    resid_gb = D * SEQ * BPV / GB                           # 0.0168 GB/layer boundary
    print(f"1 full saved layer = {vals_per_tok_layer:,} vals/tok ({layer_gb * 1e3:.1f} MB @ 4K); "
          f"1 boundary ckpt = {resid_gb * 1e3:.1f} MB")
    hdr1 = f"{'Passes R':<8} {'LogL':>4} {'Full BPTT':>14} {'Trunc k=2':>14} {'Trunc k=1':>14} {'Boundary Ckpt':>14}"
    print(hdr1)
    print("-" * len(hdr1))
    for R in (1, 2, 3, 4, 8):
        log_l = 2 + 6 * R + 2
        full_gb = log_l * layer_gb
        tr2_l = log_l if R <= 2 else (6 * 2 + 2)
        tr1_l = log_l if R <= 1 else (6 * 1 + 2)
        ckpt_gb = log_l * resid_gb + layer_gb
        print(
            f"R = {R:<4} {log_l:>4} "
            f"{full_gb:>6.2f} GB ({log_l:>2}L) "
            f"{tr2_l * layer_gb:>6.2f} GB ({tr2_l:>2}L) "
            f"{tr1_l * layer_gb:>6.2f} GB ({tr1_l:>2}L) "
            f"{ckpt_gb:>9.2f} GB"
        )

    tr = make_distance_data(10, 6, 300, seed=1)
    te = make_distance_data(10, 6, 120, seed=2)
    print("\n=== PART 2: FULL vs TRUNCATED BPTT ON LOOPED 1x6 (608 params, 450 steps) ===", flush=True)
    hdr2 = f"{'Training Rule':<28} {'MaxF':>4} {'Act BF16':>9} {'g(Win)':>6} {'g(Blk)':>6} {'Acc@6':>6} {'Loss':>6}"
    print(hdr2)
    print("-" * len(hdr2))
    runs = {}
    for label, choices, kg in [
        ("Full BPTT (fixed k=6)",       [6],             6),
        ("Trunc BPTT (fixed k=6, g=2)", [6],             2),
        ("Trunc BPTT (fixed k=6, g=1)", [6],             1),
        ("Rand depth (2..6, full)",     [2, 3, 4, 5, 6], 6),
        ("Rand depth (2..6, trunc=2)",  [2, 3, 4, 5, 6], 2),
    ]:
        m, mf, mfl, wgn, bgn = train_bptt(tr, choices, kg, steps=450, bs=12, lr=0.012, seed=7)
        acc6, l6 = eval_at(m, te, 6)
        runs[label] = m
        print(f"{label:<28} {mf:>4} {mfl * BPV:>7,} B {wgn:>6.3f} {bgn:>6.3f} {acc6:5.1f}% {l6:6.3f}", flush=True)

    print("\n=== PART 3: TEST-TIME DEPTH EXTRAPOLATION (k=1..24) ===", flush=True)
    m_fix4, _, _, _, _ = train_bptt(tr, [4], 4, steps=450, bs=12, lr=0.012, seed=7)
    m_rf = runs["Rand depth (2..6, full)"]
    m_rt = runs["Rand depth (2..6, trunc=2)"]
    print(f"{'Test k':<7} {'Fixed k=4':>10} {'Rand full':>10} {'Rand trunc=2':>13}")
    print("-" * 43)
    for k in (1, 2, 4, 6, 8, 12, 16, 20, 24):
        af, _ = eval_at(m_fix4, te, k)
        arf, _ = eval_at(m_rf, te, k)
        art, _ = eval_at(m_rt, te, k)
        print(f"k = {k:<3} {af:9.1f}% {arf:9.1f}% {art:12.1f}%", flush=True)
