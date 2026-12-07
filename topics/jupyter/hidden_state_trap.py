# hidden_state_trap.py
# Reproduces the three canonical Jupyter mutable-kernel failures using a real
# persistent Python namespace: (1) ghost-variable NameError on Restart & Run All,
# (2) out-of-order silent 4x numeric corruption, and (3) repeated Shift+Enter drift.


class NotebookKernel:
    """Minimal imperative kernel with one persistent RAM dict and execution counter."""

    def __init__(self):
        self.namespace = {}
        self.execution_count = 0

    def run_cell(self, code: str) -> int:
        # exec() models Jupyter's live kernel namespace strictly on fixed local strings.
        self.execution_count += 1
        exec(compile(code, f"<cell-{self.execution_count}>", "exec"), self.namespace)
        return self.execution_count


def restart_and_run_all(cells: list[tuple[str, str]]) -> tuple[str, dict]:
    """Execute cells strictly top-to-bottom inside a brand-new kernel namespace."""
    fresh = NotebookKernel()
    for name, code in cells:
        try:
            fresh.run_cell(code)
        except NameError as exc:
            return f"CRASH in {name}: NameError: {exc}", fresh.namespace
    return "OK", fresh.namespace


if __name__ == "__main__":
    print("=== CASE 1: GHOST VARIABLE (PASSES NOW -> CRASHES ON RESTART & RUN ALL) ===")
    k1 = NotebookKernel()
    c1_old = "threshold = 0.75"
    c1_edited = "cutoff = 0.85"  # renamed variable; Cell 3 was not updated
    c2 = "scores = [0.62, 0.81, 0.90, 0.74]"
    c3 = "passing = [s for s in scores if s >= threshold]"

    n1 = k1.run_cell(c1_old)
    n2 = k1.run_cell(c2)
    n3 = k1.run_cell(c3)
    print(f"Initial top-to-bottom [{n1},{n2},{n3}]: passing = {k1.namespace['passing']}")

    n4 = k1.run_cell(c1_edited)
    n5 = k1.run_cell(c3)
    print(f"After editing C1 to cutoff=0.85 and running C1[{n4}], C3[{n5}]:")
    print(f"  Live kernel STILL passes -> passing = {k1.namespace['passing']} (stale threshold={k1.namespace['threshold']} in RAM)")

    status1, _ = restart_and_run_all([("C1", c1_edited), ("C2", c2), ("C3", c3)])
    print(f"  Restart & Run All [1,2,3] -> {status1}")

    print("\n=== CASE 2: OUT-OF-ORDER RE-RUN (ZERO CRASH -> SILENT 4x NUMBER CHANGE) ===")
    cells2 = [
        ("C1", "scale = 2.0\nraw = [10.0, 20.0, 30.0]"),
        ("C2", "adjusted = [x * scale for x in raw]"),
        ("C3", "mean_val = sum(adjusted) / len(adjusted)"),
        ("C4", "scale = 0.5"),  # scratch override added at bottom of notebook
    ]
    k2 = NotebookKernel()
    badges = {}
    for idx in (0, 1, 2, 3, 1, 2):  # run C1->C2->C3, then C4, then scroll up and re-run C2->C3
        name, code = cells2[idx]
        badges[name] = k2.run_cell(code)
    live_mean = k2.namespace["mean_val"]
    badge_str = " ".join(f"{name}[{badges[name]}]" for name, _ in cells2)

    status2, fresh_ns2 = restart_and_run_all(cells2)
    fresh_mean = fresh_ns2["mean_val"]
    print(f"Interactive page badges: {badge_str} (non-monotonic!)")
    print(f"  Interactive kernel result: mean_val = {live_mean:.1f}")
    print(f"  Restart & Run All result : mean_val = {fresh_mean:.1f} ({status2}, {fresh_mean / live_mean:.1f}x larger, zero error!)")

    print("\n=== CASE 3: REPEATED SHIFT+ENTER ON A SELF-MUTATING CELL ===")
    cells3 = [
        ("C1", "prices = [100.0, 200.0, 300.0]"),
        ("C2", "prices = [round(p * 0.9, 6) for p in prices]"),
        ("C3", "total = round(sum(prices), 2)"),
    ]
    k3 = NotebookKernel()
    k3.run_cell(cells3[0][1])
    for run_idx in range(1, 4):
        k3.run_cell(cells3[1][1])
        k3.run_cell(cells3[2][1])
        discount_pct = 100.0 * (600.0 - k3.namespace["total"]) / 600.0
        print(f"  After running C2 {run_idx}x: total = {k3.namespace['total']:.2f} (effective discount {discount_pct:.1f}%)")
    _, fresh_ns3 = restart_and_run_all(cells3)
    print(f"  Restart & Run All  : total = {fresh_ns3['total']:.2f} (effective discount 10.0%)")
