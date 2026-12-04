# stacked_vs_looped.py
# Controlled pure-Python Transformer comparison (stdlib only):
# Pre-RMSNorm + Graph-Masked QKV Self-Attention + ReLU FFN trained with Adam.
# Task: predict exact hop distance (1..6) between Start and Goal in 10-node chains.
# Chance = 16.7%. Every extra loop extends causal reach by 1 hop at 0 extra weights.
import math
import operator
import random
import time

MUL = operator.mul
SUM = sum
BPV = 2  # 2 bytes per parameter (bfloat16 storage equivalent)


def matvec(W, x):
    return [SUM(map(MUL, row, x)) for row in W]


def rms(x, g, eps=1e-5):
    inv = 1.0 / math.sqrt(SUM(map(MUL, x, x)) / len(x) + eps)
    return [xi * inv * gi for xi, gi in zip(x, g)], inv


def rms_bwd(x, g, inv, dy):
    d = len(x)
    dg = [dyi * xi * inv for dyi, xi in zip(dy, x)]
    c = (inv * inv * inv / d) * SUM(dyi * gi * xi for dyi, gi, xi in zip(dy, g, x))
    return [inv * gi * dyi - xi * c for dyi, gi, xi in zip(dy, g, x)], dg


def softmax(z):
    m = max(z)
    ex = [math.exp(v - m) for v in z]
    s = SUM(ex)
    return [v / s for v in ex]


def make_distance_data(n_nodes, max_dist, n_samples, seed):
    rng = random.Random(seed)
    data = []
    for i in range(n_samples):
        dist = (i % max_dist) + 1
        nodes = list(range(n_nodes))
        rng.shuffle(nodes)
        adj = [set([v]) for v in range(n_nodes)]
        for a, b in zip(nodes, nodes[1:]):
            adj[a].add(b)
            adj[b].add(a)
        pos_s = rng.randrange(0, n_nodes - dist)
        start, goal = nodes[pos_s], nodes[pos_s + dist]
        data.append(([sorted(s) for s in adj], start, goal, dist - 1))
    rng.shuffle(data)
    return data


class Block:
    def __init__(self, d, d_ff, rng):
        self.d, self.d_ff = d, d_ff
        sw = 0.6 / math.sqrt(d)
        self.g1 = [1.0] * d
        self.Wq = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(d)]
        self.Wk = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(d)]
        self.Wv = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(d)]
        self.Wo = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(d)]
        self.g2 = [1.0] * d
        self.W1 = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(d_ff)]
        self.W2 = [[rng.gauss(0, sw / math.sqrt(2)) for _ in range(d_ff)] for _ in range(d)]

    def params(self):
        return [
            (False, self.g1), (True, self.Wq), (True, self.Wk),
            (True, self.Wv), (True, self.Wo), (False, self.g2),
            (True, self.W1), (True, self.W2),
        ]

    def param_count(self):
        return 2 * self.d + 4 * self.d * self.d + 2 * self.d * self.d_ff


class HopTransformer:
    def __init__(self, n_classes, d, d_ff, n_unique, n_loops, seed=7):
        rng = random.Random(seed)
        self.n_classes, self.d, self.d_ff = n_classes, d, d_ff
        self.n_unique, self.n_loops = n_unique, n_loops
        sw = 0.6 / math.sqrt(d)
        self.W_in = [[rng.gauss(0, sw) for _ in range(3)] for _ in range(d)]
        self.blocks = [Block(d, d_ff, rng) for _ in range(n_unique)]
        self.g_out = [1.0] * d
        self.W_out = [[rng.gauss(0, sw) for _ in range(d)] for _ in range(n_classes)]

    def all_params(self):
        out = [(True, self.W_in), (False, self.g_out), (True, self.W_out)]
        for b in self.blocks:
            out.extend(b.params())
        return out

    def counts(self):
        io = 3 * self.d + self.d + self.n_classes * self.d
        blk = SUM(b.param_count() for b in self.blocks)
        return io + blk, blk

    def macs_per_token(self, avg_deg=2.8):
        """Exact multiply-add operations per token for one forward pass."""
        d, d_ff = self.d, self.d_ff
        eff_depth = self.n_unique * self.n_loops
        per_blk = 4 * d * d + int(round(2 * avg_deg * d)) + 2 * d * d_ff
        io_macs = 3 * d + self.n_classes * d
        return io_macs + eff_depth * per_blk

    def forward_and_loss(self, adj, start, goal, label, grads=None, loops_override=None):
        loops = self.n_loops if loops_override is None else loops_override
        d, d_ff = self.d, self.d_ff
        T = len(adj)
        inv_s = 1.0 / math.sqrt(d)
        raw = [[1.0 if i == start else 0.0, 1.0 if i == goal else 0.0, 1.0] for i in range(T)]
        H = [matvec(self.W_in, r) for r in raw]
        caches = []
        for _ in range(loops):
            for b in self.blocks:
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
                        p, vs = pr[ix], V[s]
                        for j in range(d):
                            ctx[j] += p * vs[j]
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
                caches.append((b, H, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act))
                H = H2
        gn, ginv = rms(H[goal], self.g_out)
        probs = softmax(matvec(self.W_out, gn))
        loss = -math.log(max(probs[label], 1e-12))
        if grads is None:
            return probs, loss
        dl = list(probs)
        dl[label] -= 1.0
        gWout = grads[id(self.W_out)]
        dgn = [0.0] * d
        for i in range(self.n_classes):
            g = dl[i]
            for j in range(d):
                gWout[i][j] += g * gn[j]
                dgn[j] += g * self.W_out[i][j]
        dg_node, dgout = rms_bwd(H[goal], self.g_out, ginv, dgn)
        gg = grads[id(self.g_out)]
        for j in range(d):
            gg[j] += dgout[j]
        dH = [[0.0] * d for _ in range(T)]
        dH[goal] = dg_node
        for b, H_in, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act in reversed(caches):
            gW2, gW1, gg2 = grads[id(b.W2)], grads[id(b.W1)], grads[id(b.g2)]
            gWo, gWq, gWk, gWv, gg1 = grads[id(b.Wo)], grads[id(b.Wq)], grads[id(b.Wk)], grads[id(b.Wv)], grads[id(b.g1)]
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
                    p, vs, dvs = pr[ix], V[s], dV[s]
                    dp = 0.0
                    for j in range(d):
                        dp += dctx[j] * vs[j]
                        dvs[j] += p * dctx[j]
                    dA[ix] = dp
                dot_a = SUM(p * dp for p, dp in zip(pr, dA))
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
        gWin = grads[id(self.W_in)]
        for t in range(T):
            rt = raw[t]
            for i in range(d):
                g = dH[t][i]
                if g == 0.0:
                    continue
                for j in range(3):
                    gWin[i][j] += g * rt[j]
        return probs, loss


def train_model(n_classes, d, d_ff, n_unique, n_loops, tr, steps=450, bs=12, lr=0.012, seed=7):
    m = HopTransformer(n_classes, d, d_ff, n_unique, n_loops, seed=seed)
    params = m.all_params()
    ms = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
    vs = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
    rng = random.Random(seed + 101)
    for step in range(1, steps + 1):
        grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
        for _ in range(bs):
            a, s, g, y = tr[rng.randrange(len(tr))]
            m.forward_and_loss(a, s, g, y, grads)
        gn2 = SUM(
            SUM((v / bs) ** 2 for row in grads[id(p)] for v in row) if mat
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
    return m


def verify_gradients():
    m = HopTransformer(6, d=4, d_ff=8, n_unique=1, n_loops=2, seed=1)
    a, s, g, y = make_distance_data(6, 4, 4, seed=1)[0]
    params = m.all_params()
    grads = {id(p): ([[0.0] * len(r) for r in p] if mat else [0.0] * len(p)) for mat, p in params}
    m.forward_and_loss(a, s, g, y, grads)
    eps, max_err = 1e-6, 0.0
    for mat, p in params:
        gr = grads[id(p)]
        if mat:
            for i in range(len(p)):
                for j in range(len(p[i])):
                    orig = p[i][j]
                    p[i][j] = orig + eps
                    _, lp = m.forward_and_loss(a, s, g, y)
                    p[i][j] = orig - eps
                    _, lm = m.forward_and_loss(a, s, g, y)
                    p[i][j] = orig
                    max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[i][j]))
        else:
            for j in range(len(p)):
                orig = p[j]
                p[j] = orig + eps
                _, lp = m.forward_and_loss(a, s, g, y)
                p[j] = orig - eps
                _, lm = m.forward_and_loss(a, s, g, y)
                p[j] = orig
                max_err = max(max_err, abs((lp - lm) / (2 * eps) - gr[j]))
    return max_err


if __name__ == "__main__":
    N_NODES, MAX_DIST = 10, 6
    tr = make_distance_data(N_NODES, MAX_DIST, 300, seed=1)
    te = make_distance_data(N_NODES, MAX_DIST, 120, seed=2)
    print(f"Grad check max_err: {verify_gradients():.2e}", flush=True)
    print(f"Task: {N_NODES}-node chain, hop distance 1..{MAX_DIST} (chance 16.7%, test={len(te)})")
    hdr = f"{'Model':<12} {'Params':>6} {'BlkP':>5} {'BF16 B':>6} {'Depth':>5} {'MAC/tok':>7} {'us/ex':>5} {'Acc':>6}"
    print(hdr)
    print("-" * len(hdr))
    for name, u, l in [
        ("Shallow 1x1", 1, 1),
        ("Looped  1x2", 1, 2),
        ("Looped  1x4", 1, 4),
        ("Looped  1x8", 1, 8),
        ("Stacked 4x1", 4, 1),
        ("Stacked 8x1", 8, 1),
    ]:
        m = train_model(MAX_DIST, d=8, d_ff=16, n_unique=u, n_loops=l, tr=tr, steps=450, bs=12, lr=0.012, seed=7)
        t0 = time.perf_counter()
        ok = 0
        for a, s, g, y in te:
            pr, _ = m.forward_and_loss(a, s, g, y)
            if max(range(MAX_DIST), key=lambda i: pr[i]) == y:
                ok += 1
        us_ex = (time.perf_counter() - t0) * 1e6 / len(te)
        tot_p, blk_p = m.counts()
        macs = m.macs_per_token()
        print(f"{name:<12} {tot_p:>6,} {blk_p:>5,} {tot_p * BPV:>6,} {u * l:>5} {macs:>7,} {us_ex:>5.0f} {100.0 * ok / len(te):5.1f}%", flush=True)
