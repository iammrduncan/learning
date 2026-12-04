# loop_failure.py
# Real executed failure modes + diagnosis on the trained HopTransformer:
# 1) Naive un-normalized residual looping (no RMSNorm, no gate) -> explosion to 0.0% acc
# 2) Naive zero-shot retrofit of trained Stacked 4x1 -> coda-in norm jumps 2.8x; gate=0.05 pins it
# 3) Over-looping a k=4 trained model to k=16..24 -> residual drift drops acc 83.3% -> 52.5%
import math
import operator
from stacked_vs_looped import make_distance_data, train_model, matvec, rms, softmax

MUL, SUM = operator.mul, sum


def run_seq(m, seq_with_gates, ds, norm_on=True, measure_coda_in=False):
    d = m.d
    inv_s = 1.0 / math.sqrt(d)
    ok = 0
    norms = []
    preds = [0] * m.n_classes
    for adj, start, goal, y in ds:
        T = len(adj)
        H = [matvec(m.W_in, [1.0 if i == start else 0.0, 1.0 if i == goal else 0.0, 1.0]) for i in range(T)]
        recorded = None
        for idx, (b, g_scale) in enumerate(seq_with_gates):
            if measure_coda_in and idx == len(seq_with_gates) - 1:
                recorded = math.sqrt(SUM(v * v for v in H[goal]))
            N1 = [rms(h, b.g1)[0] if norm_on else h for h in H]
            Q = [matvec(b.Wq, n) for n in N1]
            K = [matvec(b.Wk, n) for n in N1]
            V = [matvec(b.Wv, n) for n in N1]
            Ctx = []
            for t in range(T):
                nbrs = adj[t]
                pr = softmax([SUM(map(MUL, Q[t], K[s])) * inv_s for s in nbrs])
                Ctx.append([SUM(pr[ix] * V[s][j] for ix, s in enumerate(nbrs)) for j in range(d)])
            H1 = [[H[t][j] + g_scale * matvec(b.Wo, Ctx[t])[j] for j in range(d)] for t in range(T)]
            H = [
                [
                    H1[t][j]
                    + g_scale
                    * matvec(
                        b.W2,
                        [v if v > 0.0 else 0.0 for v in matvec(b.W1, rms(H1[t], b.g2)[0] if norm_on else H1[t])],
                    )[j]
                    for j in range(d)
                ]
                for t in range(T)
            ]
        norms.append(recorded if recorded is not None else math.sqrt(SUM(v * v for v in H[goal])))
        gn = rms(H[goal], m.g_out)[0] if norm_on else H[goal]
        pr = softmax(matvec(m.W_out, gn))
        pred = max(range(m.n_classes), key=lambda i: pr[i])
        preds[pred] += 1
        if pred == y:
            ok += 1
    return 100.0 * ok / len(ds), SUM(norms) / len(norms), preds


if __name__ == "__main__":
    tr = make_distance_data(10, 6, 300, seed=1)
    te = make_distance_data(10, 6, 120, seed=2)
    m_loop4 = train_model(6, d=8, d_ff=16, n_unique=1, n_loops=4, tr=tr, steps=450, bs=12, lr=0.012, seed=7)
    m_stk4 = train_model(6, d=8, d_ff=16, n_unique=4, n_loops=1, tr=tr, steps=450, bs=12, lr=0.012, seed=7)

    print("=== 1. NAIVE UN-NORMALIZED RESIDUAL LOOP (no RMSNorm, no gate) ===", flush=True)
    for k in (1, 4, 8, 10, 12, 16, 20):
        acc, nrm, hist = run_seq(m_loop4, [(m_loop4.blocks[0], 1.0)] * k, te, norm_on=False)
        flag = "  > FP16 max!" if nrm > 65504 else ""
        print(f"  k={k:>2}: acc={acc:5.1f}% | ||h||={nrm:10.2f}{flag}", flush=True)

    print("\n=== 2. NAIVE ZERO-SHOT RETROFIT OF STACKED 4x1 (looping blocks 1-2) ===", flush=True)
    for r in (1, 2, 3, 4):
        seq_n = [(m_stk4.blocks[0], 1.0)] + [(b, 1.0) for _ in range(r) for b in (m_stk4.blocks[1], m_stk4.blocks[2])] + [(m_stk4.blocks[3], 1.0)]
        seq_g = [(m_stk4.blocks[0], 1.0)] + [(b, 1.0 if p == 0 else 0.05) for p in range(r) for b in (m_stk4.blocks[1], m_stk4.blocks[2])] + [(m_stk4.blocks[3], 1.0)]
        an, nn, _ = run_seq(m_stk4, seq_n, te, norm_on=True, measure_coda_in=True)
        ag, ng, _ = run_seq(m_stk4, seq_g, te, norm_on=True, measure_coda_in=True)
        print(f"  mid={r}x ({2+2*r:>2}L) | naive ||h||={nn:5.2f} ({an:5.1f}%) | gate=0.05 ||h||={ng:5.2f} ({ag:5.1f}%)", flush=True)

    print("\n=== 3. OVER-LOOPING TRAINED k=4 MODEL PAST ITS HORIZON (RMSNorm ON) ===", flush=True)
    for k in (1, 2, 3, 4, 8, 12, 16, 20, 24):
        acc, nrm, hist = run_seq(m_loop4, [(m_loop4.blocks[0], 1.0)] * k, te, norm_on=True)
        print(f"  k={k:>2}: acc={acc:5.1f}% | ||h||={nrm:5.2f} | preds={hist}", flush=True)
