# retrofit_existing.py
# Controlled pure-Python Transformer retrofit & continued uptraining experiment:
# Start from a pretrained standard Stacked 4x1 (1 prelude + 2 core + 1 coda = 4 blocks,
# 2,208 params) trained 400 steps on 12-node chains (hop distance 1..8, chance 12.5%).
# Base 4x1 masters 1..4 hops (100.0%) but hits its 4-layer depth wall on 5..8 hops (25.0%).
# Convert that checkpoint into a 10-logical-layer looped model (1 + 2x4 + 1, ZERO new core
# weight matrices) and compare +100 steps (+25% compute) across 4 recipes:
#   1) Naive Open Loop (gate=1.0, r=0): 3.3x step-0 norm shock -> stalls at 62.5%!
#   2) Closed-Start Gate (gate=0.0, r=0, +1.1% params): exact step-0 identity -> 87.5%.
#   3) Closed Gate + Rank-2 Adapter (gate=0.0, B=0.0, +5.4% params): exact identity -> 100.0%!
#   4) Looped From Scratch (same 2,328 params, same 100 steps): lags at 50.0%.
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
    train_model,
)

BPV = 2  # 2 bytes per parameter (bfloat16 storage equivalent)


def block_fwd(b, H, adj, d, inv_s):
    T = len(adj)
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
    return H2, (b, H, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act)


def block_bwd(cache, dH, adj, d, d_ff, inv_s, grads):
    b, H_in, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act = cache
    T = len(adj)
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
    return dH_in


class RetroLoopedModel:
    """Prelude (b0) -> Core (b1, b2) x R with boundary cross-pass gates + optional rank-r LoRA -> Coda (b3)."""

    def __init__(self, base_m, core_passes=4, init_gate=0.0, rank=0, seed=99):
        rng = random.Random(seed)
        self.n_classes = base_m.n_classes
        self.d, self.d_ff = base_m.d, base_m.d_ff
        self.core_passes = core_passes
        self.rank = rank
        self.W_in = copy.deepcopy(base_m.W_in)
        self.blocks = copy.deepcopy(base_m.blocks)
        self.g_out = copy.deepcopy(base_m.g_out)
        self.W_out = copy.deepcopy(base_m.W_out)
        self.pass_gates = [[init_gate] * self.d for _ in range(core_passes - 1)]
        self.adapters = []
        if rank > 0:
            for _ in range(core_passes - 1):
                A = [[rng.gauss(0, 0.3) for _ in range(self.d)] for _ in range(rank)]
                B = [[0.0] * rank for _ in range(self.d)]  # zero-init -> exact step-0 identity
                self.adapters.append((A, B))

    def all_params(self):
        out = [(True, self.W_in, False), (False, self.g_out, False), (True, self.W_out, False)]
        for b in self.blocks:
            for mat, p in b.params():
                out.append((mat, p, False))
        for g in self.pass_gates:
            out.append((False, g, True))
        for A, B in self.adapters:
            out.append((True, A, True))
            out.append((True, B, True))
        return out

    def count_params(self):
        base = 3 * self.d + self.d + self.n_classes * self.d + SUM(b.param_count() for b in self.blocks)
        extra = len(self.pass_gates) * self.d + len(self.adapters) * 2 * self.rank * self.d
        return base, extra

    def forward_and_loss(self, adj, start, goal, label, grads=None):
        d, d_ff = self.d, self.d_ff
        T = len(adj)
        inv_s = 1.0 / math.sqrt(d)
        raw = [[1.0 if i == start else 0.0, 1.0 if i == goal else 0.0, 1.0] for i in range(T)]
        H = [matvec(self.W_in, r) for r in raw]
        H, c_pre = block_fwd(self.blocks[0], H, adj, d, inv_s)
        pass_caches = []
        for p in range(self.core_passes):
            H_start = H
            H_mid, c1 = block_fwd(self.blocks[1], H_start, adj, d, inv_s)
            H_core, c2 = block_fwd(self.blocks[2], H_mid, adj, d, inv_s)
            if p == 0:
                H = H_core
                pass_caches.append((p, H_start, c1, c2, None, None, None))
            else:
                g = self.pass_gates[p - 1]
                delta = [[H_core[t][j] - H_start[t][j] for j in range(d)] for t in range(T)]
                if self.rank > 0:
                    A, B = self.adapters[p - 1]
                    Z = [matvec(A, H_core[t]) for t in range(T)]
                    Ad = [matvec(B, Z[t]) for t in range(T)]
                    H = [[H_start[t][j] + g[j] * delta[t][j] + Ad[t][j] for j in range(d)] for t in range(T)]
                    pass_caches.append((p, H_start, c1, c2, delta, H_core, Z))
                else:
                    H = [[H_start[t][j] + g[j] * delta[t][j] for j in range(d)] for t in range(T)]
                    pass_caches.append((p, H_start, c1, c2, delta, None, None))
        coda_in_norm = math.sqrt(SUM(v * v for v in H[goal]))
        H, c_coda = block_fwd(self.blocks[3], H, adj, d, inv_s)
        gn, ginv = rms(H[goal], self.g_out)
        probs = softmax(matvec(self.W_out, gn))
        loss = -math.log(max(probs[label], 1e-12))
        if grads is None:
            return probs, loss, coda_in_norm
        dl = list(probs)
        dl[label] -= 1.0
        gWout = grads[id(self.W_out)]
        dgn = [0.0] * d
        for i in range(self.n_classes):
            gv = dl[i]
            for j in range(d):
                gWout[i][j] += gv * gn[j]
                dgn[j] += gv * self.W_out[i][j]
        dg_node, dgout = rms_bwd(H[goal], self.g_out, ginv, dgn)
        gg = grads[id(self.g_out)]
        for j in range(d):
            gg[j] += dgout[j]
        dH = [[0.0] * d for _ in range(T)]
        dH[goal] = dg_node
        dH = block_bwd(c_coda, dH, adj, d, d_ff, inv_s, grads)
        for p, H_start, c1, c2, delta, H_core, Z in reversed(pass_caches):
            if p == 0:
                dH = block_bwd(c2, dH, adj, d, d_ff, inv_s, grads)
                dH = block_bwd(c1, dH, adj, d, d_ff, inv_s, grads)
            else:
                g = self.pass_gates[p - 1]
                gg_p = grads[id(g)]
                dH_core = [[0.0] * d for _ in range(T)]
                dH_skip = [[0.0] * d for _ in range(T)]
                for t in range(T):
                    for j in range(d):
                        dh = dH[t][j]
                        gg_p[j] += dh * delta[t][j]
                        dH_core[t][j] += dh * g[j]
                        dH_skip[t][j] += dh * (1.0 - g[j])
                if self.rank > 0:
                    A, B = self.adapters[p - 1]
                    gA, gB = grads[id(A)], grads[id(B)]
                    for t in range(T):
                        dh = dH[t]
                        zt = Z[t]
                        dz = [0.0] * self.rank
                        for i in range(d):
                            for r in range(self.rank):
                                gB[i][r] += dh[i] * zt[r]
                                dz[r] += dh[i] * B[i][r]
                        hct = H_core[t]
                        for r in range(self.rank):
                            for j in range(d):
                                gA[r][j] += dz[r] * hct[j]
                                dH_core[t][j] += dz[r] * A[r][j]
                dH_from_core = block_bwd(c2, dH_core, adj, d, d_ff, inv_s, grads)
                dH_from_core = block_bwd(c1, dH_from_core, adj, d, d_ff, inv_s, grads)
                dH = [[dH_skip[t][j] + dH_from_core[t][j] for j in range(d)] for t in range(T)]
        dH = block_bwd(c_pre, dH, adj, d, d_ff, inv_s, grads)
        gWin = grads[id(self.W_in)]
        for t in range(T):
            rt = raw[t]
            for i in range(d):
                gv = dH[t][i]
                if gv == 0.0:
                    continue
                for j in range(3):
                    gWin[i][j] += gv * rt[j]
        return probs, loss, coda_in_norm


def verify_gradients():
    """Verify exact analytical gradients across backbone, cross-pass gates, and rank-2 adapters."""
    base = HopTransformer(6, d=4, d_ff=8, n_unique=4, n_loops=1, seed=1)
    rm = RetroLoopedModel(base, core_passes=3, init_gate=0.15, rank=2, seed=5)
    # Put small non-zero values in B so A's gradient is also exercised in finite differences
    rng = random.Random(6)
    for _A, B in rm.adapters:
        for i in range(len(B)):
            for r in range(len(B[i])):
                B[i][r] = rng.gauss(0, 0.2)
    a, s, g, y = make_distance_data(8, 6, 4, seed=1)[0]
    params = rm.all_params()
    grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p, _ in params}
    rm.forward_and_loss(a, s, g, y, grads)
    eps, max_err = 1e-6, 0.0
    for mat, p, _ in params:
        gr = grads[id(p)]
        if mat:
            for i in range(len(p)):
                for j in range(len(p[i])):
                    orig = p[i][j]
                    p[i][j] = orig + eps
                    _, lp, _ = rm.forward_and_loss(a, s, g, y)
                    p[i][j] = orig - eps
                    _, lm, _ = rm.forward_and_loss(a, s, g, y)
                    p[i][j] = orig
                    max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[i][j]))
        else:
            for j in range(len(p)):
                orig = p[j]
                p[j] = orig + eps
                _, lp, _ = rm.forward_and_loss(a, s, g, y)
                p[j] = orig - eps
                _, lm, _ = rm.forward_and_loss(a, s, g, y)
                p[j] = orig
                max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[j]))
    return max_err


def eval_rm(rm, ds):
    ok_s = tot_s = ok_d = tot_d = 0
    loss = nrm = 0.0
    for a, s, g, y in ds:
        pr, l, cn = rm.forward_and_loss(a, s, g, y)
        loss += l
        nrm += cn
        pred = max(range(rm.n_classes), key=lambda i: pr[i])
        if y < 4:
            tot_s += 1
            ok_s += int(pred == y)
        else:
            tot_d += 1
            ok_d += int(pred == y)
    return 100.0 * ok_s / tot_s, 100.0 * ok_d / tot_d, 100.0 * (ok_s + ok_d) / (tot_s + tot_d), loss / len(ds), nrm / len(ds)


def uptrain(rm, tr, te, steps=100, bs=12, lr=0.015, gate_mult=3.0, seed=42):
    params = rm.all_params()
    ms = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p, _ in params}
    vs = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p, _ in params}
    rng = random.Random(seed)
    traj = []
    for step in range(1, steps + 1):
        grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p, _ in params}
        for _ in range(bs):
            a, s, g, y = tr[rng.randrange(len(tr))]
            rm.forward_and_loss(a, s, g, y, grads)
        gn2 = SUM(
            SUM((v / bs) ** 2 for row in grads[id(p)] for v in row)
            if mat
            else SUM((v / bs) ** 2 for v in grads[id(p)])
            for mat, p, _ in params
        )
        sc = min(1.0, 1.0 / (math.sqrt(gn2) + 1e-8))
        bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
        clr_base = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for mat, p, is_gate in params:
            clr = clr_base * (gate_mult if is_gate else 1.0)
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
        if step in (20, 40, 60, 80, 100):
            sa, da, aa, l, n = eval_rm(rm, te)
            gm = [round(SUM(abs(v) for v in g) / len(g), 3) for g in rm.pass_gates]
            traj.append((step, sa, da, aa, l, n, gm))
    return traj


if __name__ == "__main__":
    print(f"Grad check max_err: {verify_gradients():.2e}", flush=True)
    N_NODES, MAX_DIST = 12, 8
    tr = make_distance_data(N_NODES, MAX_DIST, 400, seed=1)
    te = make_distance_data(N_NODES, MAX_DIST, 160, seed=2)

    m_base = train_model(MAX_DIST, d=8, d_ff=16, n_unique=4, n_loops=1, tr=tr, steps=400, bs=12, lr=0.012, seed=7)
    base_rm = RetroLoopedModel(m_base, core_passes=1, init_gate=0.0, rank=0)
    b_p, _ = base_rm.count_params()
    b_s0 = eval_rm(base_rm, te)
    stk10_p = b_p + 6 * m_base.blocks[0].param_count()

    print(f"Task: {N_NODES}-node chain, hop distance 1..{MAX_DIST} (chance 12.5%, test={len(te)})")
    print(f"Base Stacked 4x1 (400 steps): {b_p:,} params ({b_p * BPV:,} B) | Stacked 10x1 equiv = {stk10_p:,} params (+{stk10_p - b_p:,})")
    print(f"  Base eval -> 1..4={b_s0[0]:5.1f}% | 5..8={b_s0[1]:5.1f}% | all={b_s0[2]:5.1f}% | loss={b_s0[3]:.4f} | coda_in={b_s0[4]:.2f}\n")

    print("=== RETROFIT TO 10 LOGICAL LAYERS (1 pre + 2 core x 4 + 1 coda, 0 new core blocks) ===", flush=True)
    hdr = f"{'Recipe (+100 steps = +25%)':<28} {'Extra':>12} {'St0 Nrm':>7} {'1..4':>6} {'5..8':>6} {'All':>6} {'Loss':>6} {'EndNrm':>6}"
    print(hdr)
    print("-" * len(hdr))
    trajs = {}
    for label, ig, rk, is_scratch in [
        ("Naive Open   (g=1.0, r=0)", 1.0, 0, False),
        ("Closed Gate  (g=0.0, r=0)", 0.0, 0, False),
        ("Closed+LoRA  (g=0.0, r=2)", 0.0, 2, False),
        ("Looped Scratch (100 steps)", 1.0, 2, True),
    ]:
        src = HopTransformer(MAX_DIST, d=8, d_ff=16, n_unique=4, n_loops=1, seed=7) if is_scratch else m_base
        rm = RetroLoopedModel(src, core_passes=4, init_gate=ig, rank=rk, seed=99)
        bp, ep = rm.count_params()
        s0 = eval_rm(rm, te)
        traj = uptrain(rm, tr, te, steps=100, bs=12, lr=0.015, gate_mult=3.0, seed=42)
        trajs[label] = (s0, traj)
        _, sa, da, aa, l, en, _ = traj[-1]
        pct = 100.0 * ep / bp
        print(f"{label:<28} +{ep:>3} ({pct:4.1f}%) {s0[4]:7.2f} {sa:5.1f}% {da:5.1f}% {aa:5.1f}% {l:6.4f} {en:6.2f}", flush=True)

    print("\n=== GATE-OPENING TRAJECTORY: Closed+LoRA (g=0.0, r=2) ===")
    s0, traj = trajs["Closed+LoRA  (g=0.0, r=2)"]
    print(f"  step  0: 1..4={s0[0]:5.1f}% | 5..8={s0[1]:5.1f}% | all={s0[2]:5.1f}% | loss={s0[3]:.4f} | coda_in={s0[4]:5.2f} | |g|=[0.0, 0.0, 0.0]")
    for st, sa, da, aa, l, en, gm in traj:
        print(f"  step{st:>3}: 1..4={sa:5.1f}% | 5..8={da:5.1f}% | all={aa:5.1f}% | loss={l:.4f} | coda_in={en:5.2f} | |g|={gm}")
