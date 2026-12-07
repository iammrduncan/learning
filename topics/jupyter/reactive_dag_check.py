# reactive_dag_check.py
# Parses Python cells with stdlib ast to build a marimo-style dependency DAG,
# contrasts imperative stale cells vs. reactive auto-updates, validates
# duplicate-definition & cycle rules, and exposes the in-place mutation blind spot.
import ast
import builtins
from collections import deque

BUILTIN_NAMES = set(dir(builtins))


def analyze_cell(code: str) -> tuple[set[str], set[str]]:
    """Return top-level (defs, external_refs) for a cell using static AST analysis."""
    tree = ast.parse(code)
    defs: set[str] = set()
    loads: set[str] = set()

    def visit_stmts(stmts, local_bound: set[str]):
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.add(node.name)
                fn_locals = local_bound | {a.arg for a in node.args.args}
                visit_expr_loads(node.body, fn_locals)
            elif isinstance(node, ast.ClassDef):
                defs.add(node.name)
            else:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        if isinstance(sub.ctx, ast.Store):
                            defs.add(sub.id)
                        elif isinstance(sub.ctx, ast.Load) and sub.id not in local_bound:
                            loads.add(sub.id)
                    elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        comp_locals = set(local_bound)
                        for gen in sub.generators:
                            for t in ast.walk(gen.target):
                                if isinstance(t, ast.Name):
                                    comp_locals.add(t.id)
                        # Remove comprehension loop targets from top-level defs/loads
                        defs.difference_update(comp_locals - local_bound)
                        loads.difference_update(comp_locals - local_bound)

    def visit_expr_loads(stmts, local_bound: set[str]):
        for node in stmts:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id not in local_bound:
                        loads.add(sub.id)

    visit_stmts(tree.body, set())
    external_refs = (loads - defs) - BUILTIN_NAMES
    return defs, external_refs


def build_dag(cells: dict[str, str]):
    """Build producer->consumer DAG and compute Kahn topological order."""
    cell_defs, cell_refs = {}, {}
    owner: dict[str, str] = {}
    duplicates = []

    for cid, code in cells.items():
        d, r = analyze_cell(code)
        cell_defs[cid], cell_refs[cid] = d, r
        for var in sorted(d):
            if var in owner:
                duplicates.append((var, owner[var], cid))
            else:
                owner[var] = cid

    if duplicates:
        var, c1, c2 = duplicates[0]
        raise ValueError(f"MultipleDefinitionError: '{var}' defined in both {c1} and {c2}")

    edges = {cid: [] for cid in cells}
    indeg = {cid: 0 for cid in cells}
    for cid, refs in cell_refs.items():
        for var in sorted(refs):
            if var in owner and owner[var] != cid:
                src = owner[var]
                if cid not in edges[src]:
                    edges[src].append(cid)
                    indeg[cid] += 1

    for cid in edges:
        edges[cid].sort()

    queue = deque(sorted(cid for cid, deg in indeg.items() if deg == 0))
    topo = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        for v in sorted(edges[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo) != len(cells):
        stuck = sorted(cid for cid in cells if cid not in topo)
        raise ValueError(f"CycleError: cyclic dependency among {stuck}")

    return cell_defs, cell_refs, edges, topo


def downstream_cells(start: str, edges: dict[str, list[str]], topo: list[str]) -> list[str]:
    """Return all descendants of start cell in valid topological order."""
    seen = set()
    q = deque(edges[start])
    while q:
        cur = q.popleft()
        if cur not in seen:
            seen.add(cur)
            q.extend(edges[cur])
    return [cid for cid in topo if cid in seen]


def run_cells(cells: dict[str, str], order: list[str], ns: dict) -> dict:
    # exec() evaluates fixed local cell snippets inside the notebook namespace.
    for cid in order:
        exec(compile(cells[cid], f"<{cid}>", "exec"), ns)
    return ns


if __name__ == "__main__":
    # Intentionally stored in scrambled visual order to show DAG independence from page layout.
    cells = {
        "C5": "summary = f'total=${final_total:.2f} (tax={tax_rate:.0%})'",
        "C4": "final_total = round(subtotal * (1.0 + tax_rate), 2)",
        "C1": "tax_rate = 0.08",
        "C3": "subtotal = sum(items)",
        "C2": "items = [50.0, 120.0, 30.0]",
    }
    defs, refs, edges, topo = build_dag(cells)

    print("=== PART 1: STATIC AST DEPENDENCY GRAPH ===")
    print(f"Page order       : {list(cells.keys())}")
    print(f"Topological order: {topo}")
    for cid in topo:
        print(f"  {cid}: defs={sorted(defs[cid])} refs={sorted(refs[cid])} -> triggers {edges[cid]}")

    print("\n=== PART 2: EDIT C1 (tax_rate 0.08 -> 0.15): IMPERATIVE VS REACTIVE ===")
    imp_ns = run_cells(cells, topo, {})
    react_ns = run_cells(cells, topo, {})
    cells["C1"] = "tax_rate = 0.15"

    # Imperative (Jupyter): user runs only edited cell C1
    run_cells(cells, ["C1"], imp_ns)
    affected = downstream_cells("C1", edges, topo)

    # Reactive (marimo-style): automatically runs C1 + affected descendants only
    run_cells(cells, ["C1"] + affected, react_ns)

    print(f"Imperative (Jupyter, ran ['C1'] only)      : tax_rate={imp_ns['tax_rate']:.2f} | final_total={imp_ns['final_total']:.2f} | {imp_ns['summary']}  [STALE: {affected}]")
    print(f"Reactive   (marimo auto, ran {['C1'] + affected}): tax_rate={react_ns['tax_rate']:.2f} | final_total={react_ns['final_total']:.2f} | {react_ns['summary']}  [STALE: []]")
    print(f"Lazy reactive mode (no auto-run)           : marks {affected} STALE; skips unrelated ['C2', 'C3']")
    print(f"Silent error in imperative notebook        : ${react_ns['final_total'] - imp_ns['final_total']:.2f} off")

    print("\n=== PART 3: REACTIVE GUARDRAILS (DUPLICATES & CYCLES) ===")
    dup_cells = dict(cells, C6="tax_rate = 0.20")
    try:
        build_dag(dup_cells)
    except ValueError as exc:
        print(f"Duplicate def caught : {exc}")

    cyc_cells = {"A": "x = y + 1", "B": "y = x + 1"}
    try:
        build_dag(cyc_cells)
    except ValueError as exc:
        print(f"Cycle caught         : {exc}")

    print("\n=== PART 4: HONEST CAVEAT (STATIC AST MISSES IN-PLACE MUTATION) ===")
    mut_cells = {
        "M1": "scores = [10, 20]",
        "M2": "avg = sum(scores) / len(scores)",
        "M3": "scores.append(90)",
    }
    m_defs, m_refs, m_edges, m_topo = build_dag(mut_cells)
    m_ns = run_cells(mut_cells, ["M1", "M2"], {})
    avg_before = m_ns["avg"]
    # Running M3 mutates the list in place without rebinding 'scores'
    run_cells(mut_cells, ["M3"] + downstream_cells("M3", m_edges, m_topo), m_ns)
    true_avg = sum(m_ns["scores"]) / len(m_ns["scores"])
    print(f"M3 AST analysis: defs={sorted(m_defs['M3'])}, refs={sorted(m_refs['M3'])}, triggers={m_edges['M3']}")
    print(f"After M3 scores.append(90): scores={m_ns['scores']} | M2 avg={m_ns['avg']:.1f} (was {avg_before:.1f}, true mean={true_avg:.1f})")
