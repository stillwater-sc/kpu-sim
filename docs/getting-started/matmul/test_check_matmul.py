#!/usr/bin/env python3
"""check_matmul.py's self-test: each check catches the fault it names.

    python3 test_check_matmul.py <run directory>     # a clean run of a generated matmul, --init none

A checker that passes every clean run proves nothing until it is seen to fail. This loads a clean
run, confirms every check holds, then breaks one thing at a time in memory and expects that check to
fail, and no other (a misrouted tile fails `order` too, where it is used):
  - a C tile's final value off by one                     -> answer
  - an input tile changed in L2                           -> inputs
  - two of a C tile's partial sums swapped (k out of order) -> partials
  - a C tile's first partial sum starting from another
    tile's result (stale accumulation)                    -> partials
  - an A tile pushed south                                -> dataflow
  - a gemm streaming before its A tile was fed into L2    -> order
  - a gemm streaming before its B tile was fed into L2    -> order
  - a merge into C starting before the previous one ended -> order
  - a C tile stored before it reached L3                  -> order
  - an L2 slot refilled before its last reader fired       -> order
  - a gemm with no STREAM transaction in L-CA's record    -> order
  - a C tile's last gemm with no DRAIN                    -> order
  - a feed with no transaction, into a slot refilled later -> order
  - a DRAIN before its own gemm fired                     -> order
  - --init asserted, and the operands saying otherwise    -> init

Exit 0 when every fault is caught, 1 when one is missed.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_matmul as cm  # noqa: E402


def run_checks(state, messages=False):
    ops, finals, copies, m, T, text, cols, init = state
    fails, checked = [], []
    cm.check_values(ops, finals, copies, init, fails, checked)
    cm.check_dataflow(text, cols, init, fails, checked)
    cm.check_order(m, T, text, fails, checked)
    kinds = {f.split(":")[0] for f in fails}
    return (kinds, fails) if messages else kinds


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    run = argv[1]
    ops, finals, copies = cm.lb_values(run)
    m, T, text, cols = cm.la_record(run)
    init = cm.detect_init(ops)
    clean = (ops, finals, copies, m, T, text, cols, init)
    missed = []

    got = run_checks(clean)
    print(f"  clean run: {'every check holds' if not got else 'FAILS ' + ', '.join(sorted(got))}")
    if got:
        return 1

    def expect(what, check, mutate, also=(), says=None):
        state = list(copy.deepcopy(clean))
        mutate(state)
        failed, messages = run_checks(tuple(state), messages=True)
        ok = check in failed and failed <= {check, *also} and (says is None or any(says in f for f in messages))
        print(f"  {'caught' if ok else 'MISSED'}  {what}: {', '.join(sorted(failed)) or 'nothing failed'}")
        if not ok:
            missed.append(what)

    def c_final(state):
        state[1][("C", 0, 0)][0][0] += 1
    expect("C[0,0]'s final value off by one", "answer", c_final)

    def input_in_l2(state):
        a = next(k for k, v in state[2].items() if k[0] == "A" and any(layer == "l2" for _, layer, _ in v))
        step, layer, mat = next(c for c in state[2][a] if c[1] == "l2")
        mat[0][0] += 1
    expect("an A tile changed in L2", "inputs", input_in_l2)

    def l2_partials(state, key):
        return [c for c in state[2][key] if c[1] == "l2"]

    def swap_partials(state):
        key = next(k for k in state[2] if k[0] == "C" and len(l2_partials(state, k)) >= 2)
        p = l2_partials(state, key)
        p[0][2][:], p[1][2][:] = copy.deepcopy(p[1][2]), copy.deepcopy(p[0][2])
    expect("two partial sums of a C tile swapped", "partials", swap_partials)

    def stale(state):
        keys = [k for k in state[2] if k[0] == "C" and l2_partials(state, k)]
        a, b = keys[0], keys[1]
        first, other = l2_partials(state, a)[0], l2_partials(state, b)[-1]
        first[2][:] = cm.add(first[2], other[2])     # the first merge adds onto another tile's result
    expect("a C tile's first merge starting from another tile's result", "partials", stale)

    def a_south(state):
        text = state[5]
        i = next(i for i, t in enumerate(text) if t.startswith("push A["))
        a = int(text[i].split("from l3[")[1].split("]")[0])
        head, tail = text[i].split(" to l3[")
        text[i] = f"{head} to l3[{a + state[6]}]" + tail[tail.index("]"):]
    # It also arrives in the wrong node, so the gemm that reads it there finds it never arrived.
    expect("an A tile pushed south", "dataflow", a_south, also=("order",))

    def stream_early(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        e = next(e for e in range(E["rows"]) if K[E["kind"][e]] == "STREAM" and E["parent"][e] == cm.NONE64)
        E["cycle"][e] = 0                             # the gemm fires before its A tile is in L2
    expect("a gemm streaming before its A tile was fed", "order", stream_early)

    def b_late(state):
        m, T, text = state[3], state[4], state[5]
        E, K, St = T["events"], m["event_kinds"], T["steps"]
        s = next(i for i, t in enumerate(text) if t.startswith("feed B["))
        e = next(e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == "BLOCK_MOVE")
        E["end"][e] = 10**12                          # B lands in L2 long after every gemm fired
    expect("a gemm streaming before its B tile was fed", "order", b_late)

    def merges_overlap(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        top = lambda s: next((e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == "DRAIN"
                              and E["parent"][e] == cm.NONE64), None)
        # An accumulating gemm whose DRAIN, and the previous DRAIN into the same C slot, both exist. The
        # previous one is made to end after this one starts: the merges overlap, while each still drains
        # after its own gemm fired.
        for s, t in enumerate(text):
            if t.startswith("call ") and " acc " in t and top(s) is not None:
                slot = t.split(" acc ")[1].rstrip(";").strip()
                prev = max(i for i in range(s) if text[i].startswith("call ") and slot in text[i].split(")")[1]
                           and top(i) is not None)
                E["end"][top(prev)] = E["cycle"][top(s)] + 1000
                return
    expect("a merge into C starting before the previous merge ended", "order", merges_overlap,
           says="partial sum")

    def store_early(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        # A C tile drained in row 0, which leaves its own L3 for the store with no hop north to check.
        s = next(i for i, t in enumerate(text) if t.startswith("drain C[")
                 and int(t.split(" to l3[")[1].split("]")[0]) < state[6])
        e = next(e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == "BLOCK_MOVE")
        E["end"][e] = 10**12                          # C reaches L3 after it was stored
    expect("a C tile stored before it reached L3", "order", store_early)

    def refill_early(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        top = lambda s, kind: next(e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == kind
                                   and E["parent"][e] == cm.NONE64)
        # A feed that refills an L2 slot, landing 1 ns before the gemm reading the slot's previous tile
        # fires: after its own tile reached L3, so only the slot's reuse is wrong.
        last, s = {}, None
        for i, t in enumerate(text):
            if t.startswith("call gemm("):
                for slot in t.split("(")[1].split(")")[0].split(", "):
                    last[slot] = i
            elif t.startswith("feed "):
                slot = t.split(" to ")[1].split(" ")[0]
                if slot in last:
                    s = i
                    break
        fire = E["cycle"][top(last[slot], "STREAM")]
        E["end"][top(s, "BLOCK_MOVE")] = fire - 1000
    expect("an L2 slot refilled before its previous tile's gemm fired", "order", refill_early)

    def no_stream(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        s = next(i for i, t in enumerate(text) if t.startswith("call "))
        for e in range(E["rows"]):
            if E["action"][e] == s and K[E["kind"][e]] == "STREAM":
                E["parent"][e] = 0                    # no longer a top-level transaction of its step
    expect("a gemm with no STREAM transaction", "order", no_stream)

    def no_feed(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        # The first feed into an L2 slot that is refilled later: its slot's residency is never established.
        slots = [t.split(" to ")[1].split(" ")[0] for t in text if t.startswith("feed ")]
        s = next(i for i, t in enumerate(text) if t.startswith("feed ")
                 and slots.count(t.split(" to ")[1].split(" ")[0]) > 1)
        for e in range(E["rows"]):
            if E["action"][e] == s and K[E["kind"][e]] == "BLOCK_MOVE":
                E["parent"][e] = 0
    expect("a feed with no BLOCK_MOVE transaction, into a slot refilled later", "order", no_feed,
           says="has no BLOCK_MOVE")

    def no_final_drain(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        s = max(i for i, t in enumerate(text) if t.startswith("call ") and " acc " in t)
        for e in range(E["rows"]):
            if E["action"][e] == s and K[E["kind"][e]] == "DRAIN":
                E["parent"][e] = 0                    # the chain's last gemm never writes C into L2
    expect("a C tile's last gemm with no DRAIN", "order", no_final_drain)

    def drain_before_fire(state):
        m, T, text = state[3], state[4], state[5]
        E, K = T["events"], m["event_kinds"]
        s = next(i for i, t in enumerate(text) if t.startswith("call ") and " to C[" in t)
        st = next(e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == "STREAM")
        dr = next(e for e in range(E["rows"]) if E["action"][e] == s and K[E["kind"][e]] == "DRAIN")
        E["cycle"][st] = E["end"][dr] + 1000          # the gemm fires after its results were drained
    expect("a DRAIN before its own gemm fired", "order", drain_before_fire)

    checked, fails = cm.check(run, "accumulate")      # the run is --init none
    ok = any(f.startswith("init:") for f in fails)
    print(f"  {'caught' if ok else 'MISSED'}  --init accumulate asserted on an --init none run")
    if not ok:
        missed.append("a mismatched --init")

    print("every fault was caught" if not missed else f"{len(missed)} fault(s) missed")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
