#!/usr/bin/env python3
"""
PE-array dataflow record checker (#836 step 2; docs/plans/pe-array-dataflow-view.md §5.4; the format:
docs/02-simulation/aflow-format.md).

Checks an aflow bundle (written by `kpu-run --run-dir <dir> --aflow ...`) for orientation and conservation: every
element moves the way the machine moves it, and every L2 row's transaction is whole and on its schedule. The record
is L-CA's own state; this checker reads it and never re-simulates the array.

Usage:
    python3 aflow_check.py <aflow-bundle> [--json] [--summary] [--verbose]

Exit codes (the same contract as mflow_check.py, dflow_check.py and tflow_check.py):
    0  every invariant holds
    1  one or more invariants are violated -- parse them and fix the root cause
    2  the bundle could not be read -- there are no violations to parse

Invariants (per recorded node). The clocks checked are the complete ones: from the window's start, short of the
window's end, the run's end (the first clock it did not execute) and `truncated_at` (the recording may hold part of
that clock); a check that needs the clock before or after skips a clock whose neighbour is not one. Rows are recorded
whole, so their clocks are checked wherever they fall:
    A0  shape       every stream is whole, and holds as many records as the manifest counts; frames are in clock
                    order, inside the window and the run; entries name a PE of the array and a location 0..5, in
                    row-major and location order, one entry per location; an A or B row names a lane of the array;
                    the commands' program steps, where named, rise with their ids
    A1  A east      an A element at PE(i, j) in clock t was at PE(i, j-1) in t-1, or (j = 0) entered the west edge on
                    row i in t-1: same command and element; and (j < C-1) it is at PE(i, j+1) in t+1; and an A that
                    entered the west edge on row i in t-1 is at PE(i, 0) in t. An A the array drops is a violation
                    wherever it drops
    A2  B south     a B element at PE(i, j) in clock t was at PE(i-1, j) in t-1, or (i = 0) entered the north edge on
                    column j in t-1; and (i < R-1) it is at PE(i+1, j) in t+1; and a B that entered the north edge on
                    column j in t-1 is at PE(0, j) in t
    A3  north only  a result passing north through PE(i, j) in t (its north register) came from PE(i+1, j) in t-1, passing
                    or launched there (its last product: the A operand marked last, whose command it is); an init climbing through PE(i, j) came from PE(i+1, j)'s init
                    register, or (i = R-1) entered the south edge on column j in t-1; an init is for its own row or one
                    above it; every result leaving the north edge on column j in t was PE(0, j)'s, passing or launched,
                    in t. And forward: a result passing or launched at PE(i > 0, j) in t passes PE(i-1, j) in t+1, and
                    one at PE(0, j) leaves the north edge in t; an init short of its row climbs to PE(i-1, j) in t+1,
                    and an init word that entered the south edge on column j in t-1 is at PE(R-1, j) in t
    A4  row order   on each column, a command's results leave the north edge in row order
    A5  operands meet  every A has its B, of the same command and element, in its PE and clock, or the product is padded
                    (and then has no B); a pass's A has none, and makes no product: no accumulator of its command
                    (#1001 step 4)
    A6  lanes       each stream buffer's left falls by exactly one a clock while it streams, naming the element it
                    streamed (element n-left-1 of the n it was written; on a seamless write, the old row's last); a
                    buffer holding elements has a frame the next clock; it is written only when it holds its credit
                    (left <= 1 the clock before), and in each A or B row's write clock, holding that row's command
                    and elements; its credit is left <= 1
    A7  rows        every row is back from L2 by its write (returned <= written), and is written read_delay clocks after
                    its read (wherever that falls), and a write needs a recorded return; a copy (a repeated init row) reads nothing: returned = issued; a row is never left
                    unwritten past its write clock, when the record's complete clocks reach it
    A8  the stream  an A or B row's elements leave its stream buffer on consecutive clocks, first at written + 1 and last
                    at written + elements (a clock recorded is that clock; one not recorded is a violation when the
                    record covers it), and its element k enters its edge (A west, B north) on its lane at
                    written + 2 + k, with the row's command, as element k0 + k of the lane's stream: k0 the elements
                    of the lane's earlier rows of the command (version 5: one vector a tile, in turn)
    A9  init rows   an init row has one word per active B column of its command (its b_lanes), and they enter the
                    south edge at written + 1, word j on column j, each naming the row's command and its row

Version 2 records carry values (the value view), and three more invariants hold them (a version-1 record has none
to check):
    A10 values move  an element keeps its value along its path: an A, a B, an init and a result passing north hold
                    the value they held a PE before (or crossed the edge with), an init latched in C-in holds the
                    word that climbed to it (a C-in with neither a pending C-in nor this row's init in the complete
                    clock before came from nowhere), a launched result holds its accumulator's last sum, and a result leaving
                    the north edge holds what PE(0, j) passed or launched
    A11 words       each written A, B or init row has its words in the words stream; element k of an A or B row
                    enters its edge holding the row's word k, and an init row's word j enters column j holding word j
    A12 the MAC     every product (an A, not a pass's) has its accumulator entry, of its command and element, and the
                    accumulator after it is its sum before (the held sum, or on a reduction's first product the
                    init in C-in, or in the init register when it reaches its PE that clock, or zero) plus A x B (minus, when negated; nothing, when padded), in the
                    node's number systems: an integer element into int32 with wrap, or fp32 fused (one rounding);
                    between products it holds its sum. A pair of number systems this checker cannot compute is
                    reported in the summary and not checked

Version 4 records carry the result side, the Combiner's receiving L1 stream buffer (#891 step 5;
docs/plans/result-path.md §3.5), and three more invariants hold it:
    A15 rows whole  a result row is whole in the clock its tile's last column's word came in (its first_in the first
                    word's), with one word from each of its tile's columns, and it is written no earlier; a written row
                    was whole; a tile's rows are written in row order; every word steered to a row has its result row
    A16 occupancy   each phase FIFO holds, at the end of a clock, what it held the clock before plus the words in less
                    the words out (a row's write takes one from each of its tile's columns), and never past the
                    receiver's depth; a clock with no frame held nothing
    A17 steering    a column's words of one phase belong to one tile at a time, in row order from row 0, and the tiles
                    in program order; every word's clock + column + phase has one parity (the phase bit agrees with the
                    clock, result-path.md §3.2)

Version 5 records (docs/plans/block-algebra-programs.md §3.1) have version 4's streams, and stream buffers as deep as
the array's sides: an A or B row is one vector, a tile's row or column, and one more invariant holds it:
    A18 depth       the manifest's a_lane_depth and b_lane_depth are R and C, and no A or B row holds more elements
                    than its side's depth
    A26 L1 ports    each stream buffer has one port in and one out, each one-way (#975): an A, B or init lane is written
                    one vector a clock, and only once the vector before it has streamed out (in the clock its last
                    element leaves only on a seamless write), and streams one vector at a time; a receiver column takes
                    one word a clock from the array, and the Combiner reads one row a clock out of the receivers
                    (numbered after the L2's A20-A25, #390 step 3)

A record that names its array's space-time map (each node's manifest `schedule`, {"tau": [ti, tj, tk], "u": [0, 0, 1]},
written from #917 on; docs/plans/space-time-schedule.md) has one more, the schedule's. A record without the map is
reported as not checked for it, never as passing it:
    A19 the map     every element crossing the west edge (A, on row i) or the north edge (B, on column j) does so at
                    tau.x of its boundary point, x = (i, 0, k) or (0, j, k), plus one offset per command, shared by all
                    its elements on both edges: clock = offset + tau_i i + tau_k k (west), offset + tau_j j + tau_k k
                    (north). The offset is the command's most common one, so an element off it is named with the clock
                    the map gives it. The map must hold C (u = (0, 0, 1)): only then do A and B cross those edges

Version 6 records (#390; docs/plans/resource-occupancy-per-clock.md §3.1) add the L2's banks: every access a bank port
served, in L2 clocks, and the L2's own counters (the manifest's bank_stats). Four invariants hold them; a node whose L2
was not observed (its l2 null) is reported as not checked for them:
    A20 ports       no bank serves more reads in an L2 clock than its read_ports, nor more writes than its write_ports
    A21 stalls      each access's stalls (the clocks it stood at its queue's head with its bank's ports taken) fit its
                    wait (served - requested), and its last stall is one of those clocks; each bank's reads, writes and
                    stalls, by client, sum to its bank_stats: equal on a run that finished with its record whole, no
                    more than them otherwise (a request still waiting when the run stopped was never served)
    A22 layout      each access names a slot and row of the L2, is in that row's bank ((slot * rows_per_slot + row
                    [+ slot with bank_skew]) mod banks; with bank groups of G, slot_groups[slot] * G + row mod G), and
                    its client its kind (reads 0-3, writes 4-6), and only a Move's write or a Writeback's read names a
                    BlockMover port
    A23 priority    in the clock an access last waited for its bank, the bank's ports of its kind were all taken; a
                    Streamer read's by Streamer reads only (it is served first), a result write's by result writes only
On an L2 in bank groups (Design B, docs/plans/l2-bank-architecture.md §3.4), two more, checked when every node's is:
    A30 operands    each gemm's A slot and B slot (its manifest operands) are in different bank groups
    A31 feed path   every Streamer read and every BlockMover fill (a Move's write) is served in the L2 clock it was
                    requested in: the operand path never waits for a bank

Version 7 records (#390 step 2) add the L2's slots: every slot-pool operation, in L2 clocks, with the slot's state
before and after. Two more invariants hold them, under the same rule for a node whose L2 was not observed:
    A24 slots       every operation is one of the protocol's (acquire FREE -> OWNED, signal OWNED -> READY, take READY
                    or READING -> READING, done READING -> READING or READY, release READY -> FREE, reacquire READY ->
                    OWNED), of a slot of the L2, from the state the slot's last operation left it in (FREE at the
                    start), naming the tile its acquire named; and every bank access is of a slot holding its tile in
                    its clock: a write's OWNED, a read's READY or READING
    A25 joins       the Streamer's bank reads are its rows that read L2 (not copies), in order, slot and row alike; each
                    landed in L2 strictly after the KPU clock it was issued, and came back to the Streamer strictly
                    after it left the L2's read pipeline (served + read_latency), the two clocks joined in picoseconds

A version-7 record with fires has one more, the join a bubble's cause is read through (#390 step 5):
    A27 gates       each fire's operand gate (a, b, init, halo) held strictly after its operand slot's last residency
                    change (an acquire, signal, release or reacquire), and that change was a signal: the slot held a
                    READY tile, not one refilling. Its result-slot gate, when the slot had been acquired before it,
                    held strictly after the slot's last residency change, and that change was a release. A slot never
                    held needs no release, and a merge's staged partial (binding bit 15) is excepted. Each gate's clock
                    is the token or credit the L2 sent, joined in picoseconds

A version-8 record carries the east receiver (#1001): a pass's elements leave the array's east edge into it, and two
more invariants hold it:
    A28 east edge   a pass's element leaves its row's east edge in the clock it is at the row's last PE, holding its
                    value there, and every pass element there leaves it; only a pass's elements leave by it
    A29 east rows   each east receiver row is a pass's, its receiver row one of the pass's lanes and its tile row that
                    lane less the pass's first, of the pass's k elements, for its result's slot, recorded once; its
                    first element comes in the clock after it left the east edge, and it is whole the clock after its
                    last did, in order; it is written no earlier, a pass's rows in row order, and the Combiner writes
                    one row a clock, east or north (A26); every element that left the east edge has its row

--summary adds each node's bank waits as a bubble's cause (the margin rule; docs/plans/resource-occupancy-per-clock.md
§3.6): a fire that waited past its pace on one binding gate, an operand's tile (its fill: the writes into its slot from
its acquire to its signal) or its result slot (its writeback: the reads out of the slot from its last signal to its
release), is credited the stalls of the queue that served that window's last access, up to the gate's margin over the
command's next-latest gate; every other stall clock, a tied gate's, a non-binding one's, or one past the margin, is
hidden. Then, per lane and over the run: the narrowest slack (written - returned, the clocks a row waited for its
write once back: read_delay less its round trip, while the write schedule holds), over every row that read L2 (an
init or vector row's too); and per A and B lane, the seamless writes and the bubbles (clocks a lane sat empty between
two of its rows).

The PE stream, the record's largest, is held as it was read and decoded a few clocks at a time, so the checker's
memory stays near the record's own size.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import bisect
import json
import math
import re
import struct
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

NEVER = 0xFFFFFFFF
LANE = struct.Struct("<HHBBH")          # 8 bytes
FRAME = struct.Struct("<II")            # a pes frame's clock and count
CLOCK = struct.Struct("<I")
FIRE = struct.Struct("<10IHH")          # version 3: a command's firing, 44 bytes
RESULT = struct.Struct("<3IHHHBB")      # version 4: a result row in the receiving buffer, 20 bytes
RWORD = struct.Struct("<IHHHBB")        # version 4: a result word into a phase FIFO, 12 bytes
RESULT_KEYS = ("first_in", "whole", "written", "command", "row", "slot", "phase", "flags")
RWORD_KEYS = ("clock", "col", "command", "row", "phase", "flags")
BANK = struct.Struct("<4IHBBHHHIBBHHH")   # version 6: an L2 bank access, 38 bytes
BANK_KEYS = ("requested", "served", "stalls", "last_stall", "bank", "kind", "client", "port", "slot", "row", "request",
             "matrix", "flags", "ti", "tj", "tk")
# The L2's clients (its Waiter): the readers, then the writers.
CLIENTS = ("streamer read", "writeback read", "partial read", "panel read", "result write", "mover write", "panel write")
STREAMER_READ, WRITEBACK_READ, RESULT_WRITE, MOVER_WRITE = 0, 1, 4, 5
SLOT = struct.Struct("<IHBBBBHHH")       # version 7: an L2 slot-pool operation, 16 bytes
SLOT_KEYS = ("clock", "slot", "from", "to", "op", "matrix", "ti", "tj", "tk")
EAST = struct.Struct("<3IHHHHHBB")      # version 8: an east receiver row, 24 bytes (#1001)
EAST_KEYS = ("first_in", "whole", "written", "command", "lane", "row", "slot", "elements", "flags", "pad")
STATES = ("FREE", "OWNED", "READY", "READING")
FREE, OWNED, READY, READING = range(4)
OPS = ("acquire", "signal", "take", "done", "release", "reacquire")
LEGAL = ({(FREE, OWNED)}, {(OWNED, READY)}, {(READY, READING), (READING, READING)}, {(READING, READING), (READING, READY)},
         {(READY, FREE)}, {(READY, OWNED)})
L2_KEYS = ("period_ps", "slots", "rows_per_slot", "banks", "row_bytes", "read_latency", "read_ports", "write_ports",
           "movers", "bank_skew")
RW_PADDED = 1
# A fire's gates, in the stream's order after `fired`, and their binding bits (bit i: GATES[i]); bit 15: a merge.
GATES = ("order", "interval", "a", "b", "init", "halo", "slot", "drain", "buffer")
G_MERGE = 1 << 15
VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8)

LOC_A, LOC_B, LOC_CIN, LOC_INIT, LOC_ACC, LOC_NORTH = range(6)
LOC_NAMES = ("A", "B", "C-in", "init", "accumulator", "north register")
WEST, NORTH_IN, SOUTH_IN, NORTH_OUT, EAST_OUT = range(5)   # EAST_OUT: version 8, a pass's elements (#1001)
F_FIRST, F_LAST, F_INIT, F_NEGATE, F_PADDED = 1, 2, 4, 8, 16
R_SEAMLESS, R_COPY = 16, 32


class Unreadable(Exception):
    pass


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _round_f32(x):
    """The fp32 nearest the exact rational `x` (ties to even), as bits: one rounding, as a fused MAC rounds."""
    neg, x = x < 0, abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()   # 2**e <= x < 2**(e+1), after the adjustment
    if Fraction(2) ** e > x:
        e -= 1
    quantum = Fraction(2) ** (max(e, -126) - 23)                 # below 2**-126, the subnormals' 2**-149
    m = x / quantum
    q = m.numerator // m.denominator
    rem = m - q
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q % 2):
        q += 1
    v = q * quantum
    bits = 0x7F800000 if v >= Fraction(2) ** 128 else _f32_bits(float(v))   # past the largest finite: infinity
    return bits | (0x80000000 if neg else 0)


def fma32(a, b, c):
    """fp32 a * b + c with one rounding, on the words' bits (IEEE 754 fusedMultiplyAdd, round to nearest even)."""
    fa, fb, fc = _f32(a), _f32(b), _f32(c)
    if not all(math.isfinite(v) for v in (fa, fb, fc)):
        return _f32_bits(fa * fb + fc)   # infinities and NaNs: the float64 result is the fp32 one
    x = Fraction(fa) * Fraction(fb) + Fraction(fc)
    if x == 0:   # an exact zero: -0 only when both addends are -0 (round to nearest)
        product_negative = (math.copysign(1, fa) < 0) != (math.copysign(1, fb) < 0)
        both_negative_zero = fa * fb == 0 and fc == 0 and product_negative and math.copysign(1, fc) < 0
        return 0x80000000 if both_negative_zero else 0
    return _round_f32(x)


class Arith:
    """The MAC of a node's number systems (its manifest's values), on 32-bit words: an integer element (intN,
    sign-extended) into int32 with wrap, or fp32 into fp32 fused. `ok` is False for a pair it cannot compute."""

    def __init__(self, values):
        self.element, self.accumulator = values["element"], values["accumulator"]
        m = re.fullmatch(r"int(\d+)", self.element)
        if m and 2 <= int(m.group(1)) <= 32 and self.accumulator == "int32":
            self.kind, self.bits = "int", int(m.group(1))
        elif self.element == self.accumulator == "fp32":
            self.kind, self.bits = "fp32", 32
        else:
            self.kind, self.bits = None, 0
        self.ok = self.kind is not None

    def _sext(self, v, bits):
        v &= (1 << bits) - 1
        return v - (1 << bits) if v >> (bits - 1) else v

    def mac(self, start, a, b, negate, has_b):
        """The accumulator's word after start + (+-a) * b; with no B (a padded product), start's."""
        if self.kind == "int":
            product = self._sext(a, self.bits) * self._sext(b, self.bits) if has_b else 0
            return (self._sext(start, 32) + (-product if negate else product)) & 0xFFFFFFFF
        if not has_b:
            return start & 0xFFFFFFFF
        return fma32(a ^ 0x80000000 if negate else a, b, start)

    def same(self, got, want):
        """Whether two words hold the same value: the same bits, or (fp32) both NaN."""
        if got == want:
            return True
        return self.kind == "fp32" and math.isnan(_f32(got)) and math.isnan(_f32(want))

    def describe(self):
        return f"{self.element} into {self.accumulator}" if self.ok else \
            f"not checked: the MAC of {self.element} into {self.accumulator} is not one this checker computes"


def _read(path):
    try:
        return Path(path).read_bytes()
    except OSError as e:
        raise Unreadable(str(e)) from e


def _int(v, lo, hi):
    """`v` when it is an integer (not a bool) in [lo, hi], else None."""
    return v if type(v) is int and lo <= v <= hi else None


def _stream_name(name):
    """Whether `name` is a file of the bundle, on every platform: a bare name, no separator, drive, root or dots."""
    return isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\:\0")


def load(bundle):
    """The bundle: its manifest and, per node, its streams' bytes. Raises Unreadable."""
    d = Path(bundle)
    try:
        man = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"manifest.json: {e}") from e
    if not isinstance(man, dict) or man.get("format") != "kpu-aflow":
        raise Unreadable("manifest.json is not a kpu-aflow manifest")
    if _int(man.get("version"), VERSIONS[0], VERSIONS[-1]) is None:
        raise Unreadable(f"version {man.get('version')!r}; this checker reads versions 1 to 8 (the integers)")
    L = LAYOUTS[man["version"]]
    nodes = man.get("nodes")
    if not isinstance(nodes, list):
        raise Unreadable("manifest.json has no nodes list")
    win = man.get("window")
    if not isinstance(win, dict):
        raise Unreadable("manifest.json has no window")
    for where, v, may_be_null in (("window.from", win.get("from"), False), ("window.to", win.get("to"), True),
                                  ("end", man.get("end"), False), ("truncated_at", man.get("truncated_at"), True)):
        if v is None and may_be_null:
            continue
        if _int(v, 0, 2**64) is None:
            raise Unreadable(f"manifest.json's {where} is {v!r}, not a clock (a non-negative integer)")
    root = d.resolve()
    out = []
    for n in nodes:
        if not isinstance(n, dict):
            raise Unreadable(f"a node entry is {n!r}, not an object")
        # The record's u16 PE coordinates bound the array; read_delay is a u32 clock count.
        R, C, D = _int(n.get("rows"), 1, 0xFFFF), _int(n.get("cols"), 1, 0xFFFF), _int(n.get("read_delay"), 0, NEVER)
        if R is None or C is None or D is None:
            raise Unreadable(f"node {n.get('node')!r}: rows {n.get('rows')!r}, cols {n.get('cols')!r} and read_delay "
                             f"{n.get('read_delay')!r} are not the array's (integers, rows and cols 1..65535)")
        streams = n.get("streams")
        if not isinstance(streams, dict) or not all(k in streams for k in L.streams):
            raise Unreadable(f"node {n.get('node')!r} does not name its {len(L.streams)} streams ({', '.join(L.streams)})")
        names = {k: streams[k] for k in L.streams}
        values = n.get("values") if L.values else None   # the number systems its values are in
        if L.values and not (isinstance(values, dict) and all(isinstance(values.get(k), str) and values[k]
                                                              for k in ("element", "accumulator"))):
            raise Unreadable(f"node {n.get('node')!r}: its values {values!r} do not name the element and accumulator "
                             f"number systems")
        for k, v in names.items():
            try:
                inside = _stream_name(v) and (d / v).resolve().parent == root
            except (OSError, ValueError):
                inside = False
            if not inside:
                raise Unreadable(f"node {n.get('node')!r}: its {k} stream {v!r} is not a file of the bundle")
        commands = n.get("commands", [])
        if not isinstance(commands, list):
            raise Unreadable(f"node {n.get('node')!r}: its commands are {commands!r}, not a list")
        by_id = {}
        for c in commands:   # an id names the rows' commands; b_lanes is an init row's width
            cid = _int(c.get("id"), 0, 0xFFFE) if isinstance(c, dict) else None
            # a count, not bounded by the array: a vector command's b_lanes counts L2 rows, not columns
            width = _int(c.get("b_lanes", 0), 0, 0xFFFF) if isinstance(c, dict) else None
            if cid is None or width is None or cid in by_id:
                raise Unreadable(f"node {n.get('node')!r}: a command {c!r} needs a distinct integer id (0..65534) "
                                 f"and an integer b_lanes")
            # its program step, the dflow's (#836): absent in a record before it, null for a command with none
            step = c.get("step")
            if step is not None and _int(step, 0, 2 ** 64 - 1) is None:
                raise Unreadable(f"node {n.get('node')!r}: command {cid}'s step {step!r} is not a step (an integer >= 0, "
                                 f"or null)")
            by_id[cid] = {"b_lanes": c["b_lanes"]} if "b_lanes" in c else {}
            # #1001: its kind (two kinds are refused with its gates, version 3), and a pass's lanes, [lane, lane + h)
            kinds = [k for k in ("vector", "stream", "pass") if c.get(k) is True]
            by_id[cid]["kind"] = kinds[0] if kinds else "gemm"
            # The L2 slots a gemm reads its two operands from (A30). _gates refuses an operand that names none.
            ops = c.get("operands")
            if isinstance(ops, dict) and not kinds and \
                    all(_int(c.get(k, 0), 1, 0xFFFF) is not None for k in ("a_lanes", "b_lanes")) and \
                    all(isinstance(ops.get(g), dict) and _int(ops[g].get("slot"), 0, 0xFFFF) is not None for g in "ab"):
                by_id[cid]["operand_slots"] = (ops["a"]["slot"], ops["b"]["slot"])
            if c.get("pass") is True:
                first, h = _int(c.get("lane"), 0, 0xFFFF), _int(c.get("a_lanes", 0), 1, 0xFFFF)
                if first is None or h is None:
                    raise Unreadable(f"node {n.get('node')!r}: command {cid} is a pass and does not say its lanes (its "
                                     f"first lane and a_lanes, #1001)")
                by_id[cid]["lanes"] = range(first, first + h)
                by_id[cid]["k"] = c.get("k")   # each lane's row holds exactly k elements (streamer.hpp)
                tile = c.get("result_tile")   # its rows' slot, out of the east receiver (A29)
                by_id[cid]["result_slot"] = tile.get("slot") if isinstance(tile, dict) else None
                by_id[cid]["first"] = first
            if c.get("stream") is True:   # the lane it holds its row in (#1001)
                # A record from #1001's step 1 marks its streams without naming their lanes: its rows are read as they
                # are (CodeRabbit's local review of #1004). A side or lane that is named must be one.
                lane = _int(c.get("lane"), 0, 0xFFFF)
                if "side" not in c and "lane" not in c:
                    by_id[cid]["side"] = by_id[cid]["lane"] = None
                elif c.get("side") not in ("A", "B") or lane is None:
                    raise Unreadable(f"node {n.get('node')!r}: command {cid} is a stream and does not say its side "
                                     f"(A or B) and lane (#1001)")
                else:
                    by_id[cid]["side"], by_id[cid]["lane"] = c["side"], lane
            if L.receiver:   # version 4: a result tile's rows (A15, A17), and whether it is the array's
                h = _int(c.get("a_lanes", 0), 0, 0xFFFF)
                if h is None or not isinstance(c.get("vector"), bool):
                    raise Unreadable(f"node {n.get('node')!r}: command {cid} does not say its a_lanes and kind (version 4)")
                by_id[cid]["a_lanes"] = h
                by_id[cid]["vector"] = c["vector"]
            if step is not None:
                by_id[cid]["step"] = step
            if L.fires:   # version 3: the gates a command has, for A13
                by_id[cid]["gates"] = _command_gates(n.get("node"), cid, c, n.get("l2"))
        receiver = n.get("receiver") if L.receiver else None   # version 4: null when no Combiner was observed
        if receiver is not None and not (isinstance(receiver, dict) and _int(receiver.get("fifo_depth"), 1, 0xFFFF)
                                         and _int(receiver.get("phase_tiles"), 1, 0xFFFF)):
            raise Unreadable(f"node {n.get('node')!r}: its receiver {receiver!r} does not say its fifo_depth and "
                             f"phase_tiles (positive integers)")
        depths = None
        if L.depths:   # version 5: each side's stream buffer depth
            depths = (_int(n.get("a_lane_depth"), 1, 0xFFFF), _int(n.get("b_lane_depth"), 1, 0xFFFF))
            if None in depths:
                raise Unreadable(f"node {n.get('node')!r}: a_lane_depth {n.get('a_lane_depth')!r} and b_lane_depth "
                                 f"{n.get('b_lane_depth')!r} are not depths (integers 1..65535, version 5)")
        schedule = None   # A19: the array's map, when the record names it (#917); a record without it is not checked
        if "schedule" in n:
            sch = n["schedule"]
            vec = lambda v: isinstance(v, list) and len(v) == 3 and all(_int(x, -(1 << 20), 1 << 20) is not None for x in v)
            if not (isinstance(sch, dict) and vec(sch.get("tau")) and vec(sch.get("u"))):
                raise Unreadable(f"node {n.get('node')!r}: its schedule {sch!r} is not a map: tau and u, three integers "
                                 f"each (within +-2^20)")
            schedule = {"tau": tuple(sch["tau"]), "u": tuple(sch["u"])}
        l2, bank_stats = _l2(n, L.slots) if L.banks else (None, None)
        raw = {k: _read(d / v) for k, v in names.items()}
        out.append({"node": n.get("node"), "R": R, "C": C, "D": D, "meta": n, "names": names, "raw": raw,
                    "commands": by_id, "L": L, "values": values, "receiver": receiver, "depths": depths,
                    "schedule": schedule, "l2": l2, "bank_stats": bank_stats})
    return {"manifest": man, "nodes": out}


def _period(v):
    """Whether `v` is a period in picoseconds: a finite positive number (not a bool). A JSON integer past a float's
    range is not one (math.isfinite would raise on it)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and v > 0
    except OverflowError:
        return False


def _l2(n, phases=False):
    """A version-6 node's L2 and its counters: (None, None) when its L2 was not observed. Raises Unreadable on an entry
    that does not say them."""
    l2, stats = n.get("l2"), n.get("bank_stats")
    if l2 is None:
        if stats is not None:
            raise Unreadable(f"node {n.get('node')!r}: bank_stats with no l2")
        return None, None
    ok = isinstance(l2, dict) and all(k in l2 for k in L2_KEYS) and isinstance(l2["bank_skew"], bool) and \
        _period(l2["period_ps"]) and \
        all(_int(l2[k], 1, 0x10000) is not None for k in ("slots", "rows_per_slot", "banks", "movers"))
    # the counts the record holds in u16 fields above; the L2's u32 capacities below (L2::Config)
    ok = ok and all(_int(l2[k], 1, NEVER) is not None for k in ("row_bytes", "read_latency", "read_ports", "write_ports"))
    # version 7: the clocks' phases, in picoseconds (A25 joins an L2 clock to a KPU clock)
    ok = ok and (not phases or all(_int(l2.get(k), 0, 2 ** 64 - 1) is not None for k in ("phase_ps", "kpu_phase_ps")))
    # ... and the two periods exactly, [num, den] picoseconds (cycle::Domain's), so edges are recomputed exactly
    ok = ok and (not phases or all(isinstance(l2.get(k), list) and len(l2[k]) == 2 and
                                   all(_int(v, 1, 2 ** 64 - 1) is not None for v in l2[k]) for k in ("period", "kpu_period")))
    if not ok:
        raise Unreadable(f"node {n.get('node')!r}: its l2 {l2!r} does not say its {', '.join(L2_KEYS)} (positive "
                         f"integers, a positive period and a boolean skew)" +
                         (", and its phase_ps and kpu_phase_ps (integers >= 0) and period and kpu_period ([num, den], "
                          "positive integers; version 7)" if phases else ""))
    # A grouped L2 (l2.hpp's BANK GROUPS): its group size and each slot's group, both or neither
    if "group" in l2 or "slot_groups" in l2:
        G, sg = l2.get("group"), l2.get("slot_groups")
        grouped = _int(G, 1, 0x10000) is not None and l2["banks"] % G == 0 and l2["rows_per_slot"] % G == 0 and \
            not l2["bank_skew"] and isinstance(sg, list) and len(sg) == l2["slots"] and \
            all(_int(g, 0, l2["banks"] // G - 1) is not None for g in sg)
        if not grouped:
            raise Unreadable(f"node {n.get('node')!r}: its l2's group {G!r} and slot_groups {sg!r} are not a bank map: a "
                             f"group size dividing the banks and the rows a slot, no bank_skew, and each slot's group")
    good = isinstance(stats, list) and len(stats) == l2["banks"]
    for b, k in enumerate(stats if good else ()):
        good = good and isinstance(k, dict) and _int(k.get("bank"), 0, 0xFFFF) == b and \
            all(_int(k.get(f), 0, 2 ** 64 - 1) is not None for f in ("reads", "writes", "stalls")) and \
            isinstance(k.get("waited"), list) and len(k["waited"]) == len(CLIENTS) and \
            all(_int(w, 0, 2 ** 64 - 1) is not None for w in k["waited"])
    if not good:
        raise Unreadable(f"node {n.get('node')!r}: its bank_stats are not one entry per bank, in order, each with its "
                         f"reads, writes, stalls and {len(CLIENTS)} waited counts (non-negative integers)")
    return l2, stats


def _command_gates(node, cid, c, l2=None):
    """The gates a version-3 command has (A13), from its manifest entry, and whether its result merges. Raises
    Unreadable on an entry that does not say."""
    lanes = {k: _int(c.get(k, 0), 0, 0xFFFF) for k in ("a_lanes", "b_lanes", "init_lanes")}
    ops, res = c.get("operands"), c.get("result_tile")
    flags = {k: c.get(k) for k in ("last", "vector", "result")}
    # A stream or a pass (#962) says so; a record from before them has neither, which reads as false (#1001).
    flags.update({k: c.get(k, False) for k in ("stream", "pass")})
    if (None in lanes.values() or not isinstance(ops, dict) or not all(isinstance(v, bool) for v in flags.values())
            or (res is not None and not (isinstance(res, dict) and isinstance(res.get("merge"), bool)))
            or flags["result"] != (res is not None)):
        raise Unreadable(f"node {node!r}: command {cid} does not say its operands, result and kind (version 3)")
    if sum(flags[k] for k in ("vector", "stream", "pass")) > 1:
        raise Unreadable(f"node {node!r}: command {cid} says more than one kind of vector, stream and pass")
    # Each operand the command has, and its result, names its L2 slot, one of the L2's when it was observed: A27 joins
    # a gate through it (CodeRabbit on #987 and its local review).
    top = l2["slots"] - 1 if isinstance(l2, dict) and _int(l2.get("slots"), 1, 0x10000) else 0xFFFF
    need = [g for g, k in (("a", "a_lanes"), ("b", "b_lanes"), ("init", "init_lanes")) if lanes[k] > 0]
    if any(g not in ops for g in need) or \
            any(not isinstance(v, dict) or _int(v.get("slot"), 0, top) is None for v in ops.values()) or \
            (res is not None and _int(res.get("slot"), 0, top) is None):
        raise Unreadable(f"node {node!r}: command {cid}'s operands and result do not each name an L2 slot "
                         f"(of its {top + 1}; version 3)")
    have = {"order", "interval"}
    have |= {g for g, k in (("a", "a_lanes"), ("b", "b_lanes"), ("init", "init_lanes")) if lanes[k] > 0}
    if "halo" in ops:
        have.add("halo")
    if flags["result"]:
        have.add("slot")
    # The Streamer's rule (streamer.hpp): only a gemm ending its reduction waits on the drain, and a vector command
    # waits for room in the vector buffer, a stream for a free lane.
    if flags["last"] and not (flags["vector"] or flags["stream"] or flags["pass"]):
        have.add("drain")
    if flags["vector"] or flags["stream"]:
        have.add("buffer")
    return {"have": have, "merge": bool(res and res["merge"])}


ROW_KEYS = ("issued", "returned", "written", "first_out", "last_out", "side", "lane", "command", "slot", "l2_row",
            "elements", "flags")
PE_KEYS = ("row", "col", "loc", "flags", "command", "k", "origin")
LANE_KEYS = ("left", "command", "credit", "loaded", "streamed_k")
EDGE_KEYS = ("clock", "edge", "index", "command", "k_or_row", "flags")


class Layout:
    """A format version's fixed-width records: version 2 appends a row's words_at, and a PE entry's and an edge
    event's value, each a u32."""

    def __init__(self, version):
        self.version = version
        self.values = version >= 2
        self.fires = version >= 3
        self.receiver = version >= 4
        self.depths = version >= 5   # the stream buffers' depths, R and C; a row is one vector (A18)
        self.banks = version >= 6    # the L2's bank accesses and counters (A20-A23)
        self.slots = version >= 7    # the L2's slot-pool operations (A24, A25)
        self.east = version >= 8     # the east receiver and the east edge (A28, A29; #1001)
        extra = "I" if self.values else ""
        self.row = struct.Struct("<5IBHHHHHB" + extra)   # 32 bytes; 36 in version 2
        self.pe = struct.Struct("<HHBBHHH" + extra)      # 12 bytes; 16
        self.edge = struct.Struct("<IBHHHB" + extra)     # 12 bytes; 16
        self.row_keys = ROW_KEYS + (("words_at",) if self.values else ())
        self.pe_keys = PE_KEYS + (("value",) if self.values else ())
        self.edge_keys = EDGE_KEYS + (("value",) if self.values else ())
        self.streams = (("rows", "lanes", "pes", "edges") + (("words",) if self.values else ()) +
                        (("fires",) if self.fires else ()) + (("results", "rwords", "fifos") if self.receiver else ()) +
                        (("banks",) if self.banks else ()) + (("slots",) if self.slots else ()) +
                        (("east",) if self.east else ()))


LAYOUTS = {v: Layout(v) for v in VERSIONS}
# The current version's, the one kpu-run writes.
ROW, PE, EDGE = LAYOUTS[VERSIONS[-1]].row, LAYOUTS[VERSIONS[-1]].pe, LAYOUTS[VERSIONS[-1]].edge


def _rows(raw, bad, L):
    rows, ROW = [], L.row
    if len(raw) % ROW.size:
        bad.append(f"rows is {len(raw)} bytes, not whole {ROW.size}-byte rows")
    for i in range(0, len(raw) - ROW.size + 1, ROW.size):
        rows.append(dict(zip(L.row_keys, ROW.unpack_from(raw, i)), index=len(rows)))
        rows[-1]["side"] = chr(rows[-1]["side"])
    return rows


def _pes_index(raw, bad, L):
    """The PE stream's frames as {clock: (byte offset, entries)}, in the stream's order; nothing decoded."""
    index, at, PE = {}, 0, L.pe
    while at < len(raw):
        if at + FRAME.size > len(raw):
            bad.append(f"pes ends inside a frame header at byte {at}")
            break
        clock, count = FRAME.unpack_from(raw, at)
        at += FRAME.size
        if count == 0 or at + count * PE.size > len(raw):
            bad.append(f"pes frame at clock {clock} holds {count} entries, past the stream's end or none")
            break
        if clock in index:
            bad.append(f"pes has two frames for clock {clock}")
        else:
            index[clock] = (at, count)
        at += count * PE.size
    return index


def _pe_entries(raw, where, L):
    at, count = where
    return [dict(zip(L.pe_keys, L.pe.unpack_from(raw, at + k * L.pe.size))) for k in range(count)]


def _lanes_index(raw, width, bad):
    index = {}
    if len(raw) % width:
        bad.append(f"lanes is {len(raw)} bytes, not whole {width}-byte frames")
    for at in range(0, len(raw) - width + 1, width):
        (clock,) = CLOCK.unpack_from(raw, at)
        if clock in index:
            bad.append(f"lanes has two frames for clock {clock}")
        else:
            index[clock] = at
    return index


def _lane_frame(raw, at, lanes):
    return [dict(zip(LANE_KEYS, LANE.unpack_from(raw, at + CLOCK.size + m * LANE.size))) for m in range(lanes)]


def _edges(raw, bad, L):
    EDGE = L.edge
    if len(raw) % EDGE.size:
        bad.append(f"edges is {len(raw)} bytes, not whole {EDGE.size}-byte events")
    return [EDGE.unpack_from(raw, i) for i in range(0, len(raw) - EDGE.size + 1, EDGE.size)]


def _words(raw, bad):
    if len(raw) % 4:
        bad.append(f"words is {len(raw)} bytes, not whole 4-byte words")
    return struct.unpack_from(f"<{len(raw) // 4}I", raw) if raw else ()


def _fires(raw, bad):
    """A version-3 node's fires: {"command", "binding", "fired", and each gate's clock (NEVER: not the command's)}."""
    if len(raw) % FIRE.size:
        bad.append(f"fires is {len(raw)} bytes, not whole {FIRE.size}-byte fires")
    out = []
    for i in range(0, len(raw) - FIRE.size + 1, FIRE.size):
        v = FIRE.unpack_from(raw, i)
        out.append(dict(zip(("fired",) + GATES, v[:10]), command=v[10], binding=v[11]))
    return out


def _records(raw, bad, st, keys, name):
    """A version-4 stream of fixed-width records, each a dict of `keys`."""
    if len(raw) % st.size:
        bad.append(f"{name} is {len(raw)} bytes, not whole {st.size}-byte records")
    return [dict(zip(keys, st.unpack_from(raw, i))) for i in range(0, len(raw) - st.size + 1, st.size)]


def _check_ports(bad, rows, results, rwords, streams=frozenset(), held=None, east=()):
    """A26 on a version-5 node: each L1 stream buffer has one port in and one out, each one-way (#975). An A, B or
    init lane's in-port (the Streamer's write) takes one vector a clock, and only when the lane has streamed out the
    vector before it (one buffer a lane, a vector deep: A18), bar a seamless write in the clock that vector's last
    element leaves; its out-port (into the array) streams one vector at a time. A receiver column's in-port (the
    array's) takes one word a clock; the receivers' out-port (the Combiner's read into the L2 crossing) one row a clock."""
    lanes = defaultdict(list)
    for w in rows:
        if w["side"] in "ABI" and w["written"] != NEVER:
            lanes[(w["side"], w["lane"])].append(w)
    for (side, lane), ws in lanes.items():
        ws.sort(key=lambda w: (w["written"], w["index"]))
        name = f"{'init' if side == 'I' else side} lane {lane}"
        for a, b in zip(ws, ws[1:]):
            what = f"{name}: row {b['index']} (command {b['command']}) written at {b['written']}"
            if b["written"] == a["written"]:
                bad("A26", f"{what}, the clock row {a['index']} was written: its port takes one vector a clock")
                continue
            # its last element's clock: recorded, or (a record that stops mid-vector) the one A8 gives it, a vector
            # streaming on consecutive clocks (CodeRabbit's local review of #390 step 3b)
            if a["last_out"] != NEVER:
                end = a["last_out"]
            elif a["first_out"] != NEVER:
                end = a["first_out"] + (a["elements"] - 1 if a["side"] in "AB" else 0)
            elif a["side"] in "AB" and a["command"] in streams:   # #1001: a stream's row is held until its pass
                if a["index"] not in (held or {}):   # starts it, at its fire + 1 (A8); one no pass takes stays
                    bad("A26", f"{what}, while row {a['index']}, a stream's (command {a['command']}), is held in it "
                               "and no pass starts it (CodeRabbit on #1004)")
                    continue
                end = held[a["index"]][1] + a["elements"]
            elif a["side"] in "AB":   # written, its stream all past the record: A8 streams it from written + 1
                end = a["written"] + a["elements"]   # (CodeRabbit on #982)
            else:
                continue   # an init row whose words are past the record
            if b["written"] < end or (b["written"] == end and not b["flags"] & R_SEAMLESS):
                bad("A26", f"{what}, while row {a['index']} still streams out of it (to {end}): one vector deep, "
                           "it is written once that row's last element leaves" +
                           (" (in that clock only on a seamless write)" if b["written"] == end else ""))
            if a["first_out"] != NEVER and b["first_out"] != NEVER and b["first_out"] <= end:
                bad("A26", f"{name}: rows {a['index']} and {b['index']} both stream in clock {b['first_out']}: its "
                           "port into the array streams one vector at a time")
    taken = defaultdict(list)
    for x in rwords:
        taken[(x["clock"], x["col"])].append(x)
    for (t, j), xs in sorted(taken.items()):
        if len(xs) > 1:
            bad("A26", f"clock {t}: receiver column {j} took {len(xs)} words (rows {[x['row'] for x in xs]}): its port "
                       "from the array takes one word a clock")
    out = defaultdict(list)
    for r in list(results) + list(east):   # the east receiver's rows too (version 8): one port into the L2 crossing
        if r["written"] != NEVER:
            out[r["written"]].append(r)
    for t, rs in sorted(out.items()):
        if len(rs) > 1:
            bad("A26", f"clock {t}: {len(rs)} result rows left the receivers ({[(r['command'], r['row']) for r in rs]}): "
                       "the Combiner's port reads one row a clock")


def _check_east(bad, east, edges, commands, inside, end, cut, failed=False, receiver=None):
    """A29 on a version-8 node (#1001): the east receiver. Each row is a pass's, the receiver's row a lane of the pass,
    its tile row that lane less the pass's first, of the pass's k elements, into its result's slot, recorded once. Its
    first element comes in the clock after it left the east edge, and the row is whole the clock after its last left
    it, in order; it is written no earlier, and a pass's rows are written in row order. Every element that left the east
    edge has its row, once the clock after it left is one the run executed and the recording reached. A node whose
    Combiner was not observed (receiver null) records no east rows, and is not checked for them."""
    out = defaultdict(list)   # (lane, command) -> [(clock, k)], what left the east edge
    once = set()
    for e in edges:   # on every node, its Combiner observed or not (CodeRabbit on #1005)
        if e[1] == EAST_OUT:
            if (e[0], e[2], e[3], e[4]) in once:   # CodeRabbit on #1005: a second event would hide the first's value
                bad("A0", f"clock {e[0]}: command {e[3]}'s element {e[4]} left the east edge on row {e[2]} twice")
                continue
            once.add((e[0], e[2], e[3], e[4]))
            out[(e[2], e[3])].append((e[0], e[4]))
    if receiver is None:
        if east:
            bad("A0", "the node records east receiver rows, and its manifest's receiver is null")
        return

    def ran(t):   # as _check_receiver's: the rows are recorded whole, so their clocks are bounded by the run
        return (t < end or (t == end and failed)) and (cut is None or t <= cut)

    def whole_clock(t):   # a clock all of whose events are recorded: not the one the run failed in, nor the one the
        return t < end and (cut is None or t < cut)   # recording stopped in, which keeps its events up to the stop

    seen = {}
    for r in east:
        cid, lane = r["command"], r["lane"]
        c = commands.get(cid, {})
        what = f"east row {r['row']} of command {cid} (the receiver's row {lane})"
        if c.get("kind") != "pass":
            bad("A29", f"{what}: command {cid} is no pass")
            continue
        if (cid, lane) in seen:
            bad("A29", f"{what} is recorded twice")
            continue
        seen[(cid, lane)] = r
        for k in ("first_in", "whole", "written"):   # the local review of step 3a
            if r[k] != NEVER and not ran(r[k]):
                bad("A0", f"{what}: its {k} clock {r[k]} is one the run did not execute or the recording did not "
                          f"reach (end {end}, stopped {cut})")
        if lane not in c["lanes"] or r["row"] != lane - c["first"]:
            bad("A29", f"{what}: the pass's lanes are {c['first']}..{c['first'] + len(c['lanes']) - 1}, so receiver row "
                       f"{lane} is " + (f"its tile row {lane - c['first']}" if lane in c["lanes"] else "none of its"))
        if r["elements"] != c.get("k"):
            bad("A29", f"{what} holds {r['elements']} elements, not the pass's {c.get('k')}")
        if c.get("result_slot") is not None and r["slot"] != c["result_slot"]:
            bad("A29", f"{what} is for slot {r['slot']}, not its result's slot {c['result_slot']}")
        got = sorted(out.get((lane, cid), []))
        if [k for _, k in got] != sorted(k for _, k in got):
            bad("A29", f"{what}: its elements left the east edge out of order")
        first = next((t for t, k in got if k == 0), None)
        last = next((t for t, k in got if k == r["elements"] - 1), None)
        # Its first element in, and its last, are required only once the clock after it left is wholly recorded: a run
        # or a recording that stopped there kept none of that clock's arrivals, or only some (CodeRabbit on #1005).
        if (first is not None and inside(first) and r["first_in"] != first + 1
                and (r["first_in"] != NEVER or whole_clock(first + 1))):
            bad("A29", f"{what}: its first element came in at {r['first_in']}, not at {first + 1}, the clock after it "
                       f"left the east edge")
        if (last is not None and inside(last) and r["whole"] != last + 1
                and (r["whole"] != NEVER or whole_clock(last + 1))):
            bad("A29", f"{what} is whole at {r['whole']}, not at {last + 1}, the clock after its last element left the "
                       f"east edge")
        if r["whole"] != NEVER and r["first_in"] != NEVER and r["whole"] < r["first_in"]:
            bad("A29", f"{what} is whole at {r['whole']}, before its first element came in at {r['first_in']}")
        if r["written"] != NEVER and (r["whole"] == NEVER or r["written"] < r["whole"]):
            bad("A29", f"{what} was written at {r['written']}, " + ("and was never whole" if r["whole"] == NEVER
                                                                     else f"before it was whole at {r['whole']}"))
    for (lane, cid), got in sorted(out.items()):   # its row opens the clock after its first element left the edge
        if (cid, lane) not in seen and whole_clock(min(t for t, _ in got) + 1):
            bad("A29", f"clock {min(t for t, _ in got)}: command {cid}'s elements left the east edge on row {lane}, "
                       f"and the east receiver has no row of them")
    by_cmd = defaultdict(list)
    for r in seen.values():
        if r["written"] != NEVER:
            by_cmd[r["command"]].append(r)
    for cid, rs in sorted(by_cmd.items()):
        order = [r["row"] for r in sorted(rs, key=lambda r: r["written"])]
        if order != list(range(len(order))):   # from row 0, none skipped (as the north receiver's, A15)
            bad("A29", f"command {cid}'s east rows are written in the order {order[:8]}, not row order from row 0")


def _results(raw, bad):
    return _records(raw, bad, RESULT, RESULT_KEYS, "results")


def _east(raw, bad):
    return _records(raw, bad, EAST, EAST_KEYS, "east")


def _rwords(raw, bad):
    return _records(raw, bad, RWORD, RWORD_KEYS, "rwords")


def _banks(raw, bad):
    return _records(raw, bad, BANK, BANK_KEYS, "banks")


def _fifos(raw, C, bad):
    """A version-4 node's FIFO frames: [(clock, [occupancy of column j's phase p at 2j + p])]."""
    width = CLOCK.size + 4 * C
    if len(raw) % width:
        bad.append(f"fifos is {len(raw)} bytes, not whole {width}-byte frames")
    occ = struct.Struct(f"<I{2 * C}H")
    return [(v[0], list(v[1:])) for v in (occ.unpack_from(raw, i) for i in range(0, len(raw) - width + 1, width))]


def decode(node):
    """A node's streams, every one decoded into records (the self-test edits these), plus shape problems (A0). The
    checker itself decodes the PE and lane streams a few frames at a time."""
    raw, bad, L = node["raw"], [], node["L"]
    rows = _rows(raw["rows"], bad, L)
    pes = {t: _pe_entries(raw["pes"], w, L) for t, w in _pes_index(raw["pes"], bad, L).items()}
    width = CLOCK.size + (node["R"] + node["C"]) * LANE.size
    lanes = {t: _lane_frame(raw["lanes"], at, node["R"] + node["C"])
             for t, at in _lanes_index(raw["lanes"], width, bad).items()}
    edges = [dict(zip(L.edge_keys, e)) for e in _edges(raw["edges"], bad, L)]
    return rows, pes, lanes, edges, bad


def decode_words(node):
    """A version-2 node's words stream, as a list (the self-test edits it); [] for version 1."""
    return list(_words(node["raw"]["words"], [])) if node["L"].values else []


# The first clock a violation's message names, for a reader that jumps to it (the occupancy page's invariants panel,
# #390 step 4c): "L2 clock n" is the L2's clock; "clock n", "KPU clock n" and a bare "at n" (a row "read at n",
# "written at n") the KPU's. "words at n" is a word's offset in the words stream, not a clock.
CLOCK_IN_MESSAGE = re.compile(r"\b(?:(L2 |KPU )?clock|(?<!words )at) (\d+)")


def message_clock(msg):
    """(clock, domain) of the first clock `msg` names: domain "l2" or "kpu"; (None, None) when it names none."""
    m = CLOCK_IN_MESSAGE.search(msg)
    return (int(m.group(2)), "l2" if m.group(1) == "L2 " else "kpu") if m else (None, None)


class Report:
    def __init__(self):
        self.violations = []
        self.checked = []
        self.summary = []
        self.not_checked = []   # the invariants a record cannot be checked for, and why (A19 without the map)
        self.total = 0   # every violation, the ones the limit kept out of `violations` included

    def bad(self, inv, node, msg):
        clock, domain = message_clock(msg)
        self.violations.append({"invariant": inv, "node": node, "message": msg, "clock": clock, "domain": domain})


def check(rec, limit=20):
    """Every invariant on every node. `limit`: violations kept per invariant and node (`total` counts them all)."""
    rep = Report()
    man = rec["manifest"]
    win = man["window"]   # its clocks are integers: load() refuses a manifest whose are not
    lo, end, to, cut = win["from"], man["end"], win.get("to"), man.get("truncated_at")
    # The clocks a record may carry: the window's, up to the run's end, and none past the clock the recording stopped
    # (which may hold part of its clock: a fault's frame, or what came before the cap).
    last = min(x for x in (end, None if to is None else to - 1, cut) if x is not None)
    # The complete clocks, the ones checked: [lo, hi), short of the window's end, the run's end (the first clock it
    # did not execute) and the clock the recording stopped in.
    hi = min(x for x in (end, to, cut) if x is not None)
    values = all(node["L"].values for node in rec["nodes"]) and rec["nodes"]
    fires = all(node["L"].fires for node in rec["nodes"]) and rec["nodes"]
    receiver = all(node["L"].receiver for node in rec["nodes"]) and rec["nodes"]
    depths = all(node["L"].depths for node in rec["nodes"]) and rec["nodes"]
    rep.checked = [f"A{i}" for i in range(19 if depths else 18 if receiver else 15 if fires else 13 if values else 10)]
    # A19 only when every node names its map: a record without it is not checked, and says so (never a pass).
    if rec["nodes"] and all(node["schedule"] is not None for node in rec["nodes"]):
        rep.checked.append("A19")
    else:
        rep.not_checked.append("A19: the record carries no schedule map (each node's manifest schedule, tau and u, "
                               "written from #917 on)")
    # A20-A23 when every node is version 6 with its L2 observed; a node without says so (never a pass).
    grouped = False
    if rec["nodes"] and all(node["L"].banks for node in rec["nodes"]):
        unseen = [node["node"] for node in rec["nodes"] if node["l2"] is None]
        slots = all(node["L"].slots for node in rec["nodes"])
        rules = ("A20-A25" + (", A27" if fires else "")) if slots else "A20-A23"
        if unseen:
            rep.not_checked.append(f"{rules}: node(s) {unseen}: the L2 was not observed (l2 null)")
        else:
            rep.checked += ["A20", "A21", "A22", "A23"] + (["A24", "A25"] if slots else [])
            # A30-A31 hold a grouped L2 (Design B); an L2 without groups has none to hold, so they are not named
            grouped = all("group" in node["l2"] for node in rec["nodes"])
    if depths:   # A26, the L1 ports: a version-5 record's (one vector a buffer), after the L2's numbers
        rep.checked.append("A26")
    if rec["nodes"] and all(node["L"].slots and node["L"].fires and node["l2"] is not None for node in rec["nodes"]):
        rep.checked.append("A27")   # the gates' joins (#390 step 5); a node with no L2 observed is named above
    if rec["nodes"] and all(node["L"].east for node in rec["nodes"]):
        rep.checked.append("A28")   # the east edge (#1001)
        unseen = [node["node"] for node in rec["nodes"] if node["receiver"] is None]
        if unseen:   # the east receiver is the Combiner's: a node without it observed is not checked for A29
            rep.not_checked.append(f"A29: node(s) {unseen}: the Combiner was not observed (receiver null)")
        else:
            rep.checked.append("A29")
    if grouped:
        rep.checked += ["A30", "A31"]
    whole = cut is None and "failure" not in man   # A21: the counters are the stream's sums only on a whole record
    for node in rec["nodes"]:
        _check_node(rep, node, lo, hi, last, limit, end, cut, "failure" in man)
        if node["L"].banks:
            _check_banks(rep, node, limit, whole)
        if node["L"].slots:
            _check_slots(rep, node, limit, whole, end, "failure" in man)
            if node["L"].fires and node["l2"] is not None:
                _check_causes(rep, node, limit)
    return rep


def _edge(n, period, phase):
    """Clock n's edge in picoseconds: phase + floor(n * num / den), exactly as cycle::Domain::edge (time.hpp) gives it,
    from the period's [num, den] (never the rounded period_ps)."""
    return phase + n * period[0] // period[1]


def _check_slots(rep, node, limit, whole, end, failed):
    """A0, A24 and A25 on a version-7 node's slots stream, its banks and its rows; the summary's slots line. `end`: the
    run's first unexecuted KPU clock, or with `failed` the clock it failed in (executed in part): no operation is in an
    L2 clock past it."""
    n, shape, counts = node["node"], [], defaultdict(int)
    ops = _records(node["raw"]["slots"], shape, SLOT, SLOT_KEYS, "slots")

    def bad(inv, msg):
        counts[inv] += 1
        rep.total += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    for msg in shape:
        bad("A0", msg)
    cm = node["meta"].get("counts") if isinstance(node["meta"].get("counts"), dict) else {}
    if "slots" in cm and cm["slots"] != len(ops):
        bad("A0", f"the manifest counts {cm['slots']} slots; the stream holds {len(ops)}")
    l2 = node["l2"]
    if l2 is None:
        if ops:
            bad("A0", f"{len(ops)} slot operations, and no l2: a node whose L2 was not observed records none")
        _finish(rep, n, counts, limit, None, "slots")
        return
    Pk, Pl, phk, phl = l2["kpu_period"], l2["period"], l2["kpu_phase_ps"], l2["phase_ps"]
    stop = _edge(end, Pk, phk)   # no operation after the run's end: an L2 edge at it may have run, one past it did not
    # A24: each operation legal, from where the slot's last left it, on the tile its acquire named
    state, tile, by_slot = {}, {}, defaultdict(list)   # by slot: [(clock, to, tile)] in order
    for i, o in enumerate(ops):
        what = f"operation {i} ({OPS[o['op']] if o['op'] < len(OPS) else 'op ' + str(o['op'])} of slot {o['slot']} at " \
               f"L2 clock {o['clock']})"
        if i and o["clock"] < ops[i - 1]["clock"]:
            bad("A0", f"{what}: before operation {i - 1}'s clock {ops[i - 1]['clock']}: the stream is in the L2's order")
        if _edge(o["clock"], Pl, phl) > stop:
            bad("A0", f"{what}: after the run's {'failure in' if failed else 'end at'} KPU clock {end}")
        if o["slot"] >= l2["slots"] or o["op"] >= len(OPS) or o["from"] >= 4 or o["to"] >= 4:
            bad("A24", f"{what}: not an operation of the protocol on a slot of the L2's {l2['slots']}")
            continue
        t = (o["matrix"], o["ti"], o["tj"], o["tk"])
        before = state.get(o["slot"], FREE)
        if (o["from"], o["to"]) not in LEGAL[o["op"]]:
            bad("A24", f"{what}: {STATES[o['from']]} -> {STATES[o['to']]}, not a {OPS[o['op']]}")
        if o["from"] != before:
            bad("A24", f"{what}: from {STATES[o['from']]}, but the slot was {STATES[before]}")
        if o["op"] == 0:
            tile[o["slot"]] = t
        elif tile.get(o["slot"]) != t:
            bad("A24", f"{what}: names tile {t}, the slot holds {tile.get(o['slot'])}")
        state[o["slot"]] = o["to"]
        by_slot[o["slot"]].append((o["clock"], o["to"], t))
    # A24: every bank access of a slot holding its tile in its clock, in the state its kind needs
    acc = _banks(node["raw"]["banks"], [])
    end = ops[-1]["clock"] if ops else -1   # a partial record's accesses past its last operation are not checked
    for i, a in enumerate(acc):
        if a["served"] > end and not whole:
            continue
        seq = by_slot.get(a["slot"], [])
        k = bisect.bisect_left(seq, (a["served"],))
        during = [(seq[k - 1][1], seq[k - 1][2])] if k else [(FREE, None)]   # its state entering the clock
        while k < len(seq) and seq[k][0] == a["served"]:
            during.append((seq[k][1], seq[k][2]))
            k += 1
        want = (OWNED,) if a["kind"] else (READY, READING)
        t = (a["matrix"], a["ti"], a["tj"], a["tk"])
        if not any(st in want and tl == t for st, tl in during):
            bad("A24", f"access {i} ({CLIENTS[a['client']] if a['client'] < len(CLIENTS) else a['client']} of slot "
                       f"{a['slot']} row {a['row']} at L2 clock {a['served']}): the slot was "
                       f"{', '.join(STATES[st] for st, _ in during)} in that clock, not "
                       f"{' or '.join(STATES[w] for w in want)} with tile {t}")
    # A25: the Streamer's reads are its rows that read L2, in order, and each is in time on both sides
    rows = [w for w in _rows(node["raw"]["rows"], [], node["L"]) if not w["flags"] & R_COPY]
    reads = [a for a in acc if a["client"] == STREAMER_READ]
    if len(reads) != len(rows) if whole else len(reads) > len(rows):
        bad("A25", f"{len(reads)} Streamer reads of the banks, and {len(rows)} rows that read L2")
    for i, (a, w) in enumerate(zip(reads, rows)):
        what = f"Streamer read {i} (slot {a['slot']} row {a['row']}; row {w['index']}, {w['side']} lane {w['lane']} " \
               f"of command {w['command']})"
        if (a["slot"], a["row"]) != (w["slot"], w["l2_row"]):
            bad("A25", f"{what}: the row read slot {w['slot']} row {w['l2_row']}")
            continue
        if w["issued"] != NEVER and _edge(a["requested"], Pl, phl) <= _edge(w["issued"], Pk, phk):
            bad("A25", f"{what}: landed at L2 clock {a['requested']}, not after its issue at KPU clock {w['issued']}")
        if w["returned"] != NEVER and \
                _edge(w["returned"], Pk, phk) <= _edge(a["served"] + l2["read_latency"], Pl, phl):
            bad("A25", f"{what}: back at KPU clock {w['returned']}, not after it left the L2 at L2 clock "
                       f"{a['served'] + l2['read_latency']} (served {a['served']} + read_latency {l2['read_latency']})")
    held = {s: STATES[st] for s, st in sorted(state.items()) if st != FREE}
    _finish(rep, n, counts, limit, {"operations": len(ops), "by_op": {OPS[k]: sum(1 for o in ops if o["op"] == k)
                                                                      for k in range(len(OPS))},
                                    "held_at_end": held}, "slots")


GATES = ("order", "interval", "a", "b", "init", "halo", "slot", "drain", "buffer")
READS_OUT = (WRITEBACK_READ, 2, 3)   # a slot's reads that free it: a Writeback's, a partial's, a panel's


def _check_causes(rep, node, limit):
    """A27, and the summary's causes, on a node with fires, slots and its L2 observed."""
    n, counts = node["node"], defaultdict(int)

    def bad(inv, msg):
        counts[inv] += 1
        rep.total += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    summary = _causes(bad, _records(node["raw"]["slots"], [], SLOT, SLOT_KEYS, "slots"), _banks(node["raw"]["banks"], []),
                      _fires(node["raw"]["fires"], []),
                      {c.get("id"): c for c in node["meta"].get("commands") or [] if isinstance(c, dict)}, node["l2"])
    _finish(rep, n, counts, limit, summary, "causes")


def _causes(bad, ops, acc, fires, cmds, l2):
    """A27 on one node's slot operations, bank accesses and fires (`cmds`: its manifest commands by id), and each
    bubble's bank waits, credited by the margin rule (the module docstring). Returns the summary's causes."""
    Pk, Pl, phk, phl = l2["kpu_period"], l2["period"], l2["kpu_phase_ps"], l2["phase_ps"]
    kp = lambda c: _edge(c, Pk, phk)
    lp = lambda c: _edge(c, Pl, phl)
    by_slot = defaultdict(list)   # slot -> its operations, in order
    for o in ops:
        by_slot[o["slot"]].append(o)
    acc_by_slot = defaultdict(list)
    for i, a in enumerate(acc):
        acc_by_slot[a["slot"]].append(i)

    def last(slot, kinds, before_ps):
        """The slot's last operation of `kinds` at an L2 edge at or before `before_ps`, else None."""
        got = None
        for o in by_slot.get(slot, []):
            if o["op"] in kinds and lp(o["clock"]) <= before_ps:
                got = o
        return got

    # The operations that change what a slot holds: acquire, signal, release, reacquire (take and done do not). A
    # gate joins through the slot's last one strictly before it, so a slot refilled since its last signal holds no
    # tile ready (CodeRabbit's local review of step 5a).
    RESIDENCY = (0, 1, 4, 5)

    def window(slot, lo, hi, kinds, clients):
        """The accesses of `slot` of `kinds` by `clients` served in L2 clocks (lo, hi]."""
        return [i for i in acc_by_slot.get(slot, []) if acc[i]["kind"] in kinds and acc[i]["client"] in clients
                and lo < acc[i]["served"] <= hi]

    credited = set()   # each access's stalls are credited to one bubble at most
    bubbles, stalls_total = [], sum(a["stalls"] for a in acc)
    credited_ps = 0
    for f in fires:
        if f["fired"] == NEVER:
            continue
        c = cmds.get(f["command"]) or {}
        operands = c.get("operands") or {}
        result_slot = (c.get("result_tile") or {}).get("slot")
        joins = {}   # gate -> (the slot, the window's accesses)
        # A pass reads no tile: its a gate is its lanes held, with no slot signal to join (#1001)
        for g in () if c.get("pass") is True else ("a", "b", "init", "halo"):
            slot = (operands.get(g) or {}).get("slot")
            if f[g] == NEVER or slot is None:
                continue
            what = f"command {f['command']}'s {g} gate at KPU clock {f[g]} (slot {slot})"
            sig = last(slot, RESIDENCY, kp(f[g]) - 1)   # the slot's last change strictly before the gate
            if sig is None or sig["op"] != 1:
                bad("A27", f"{what}: no signal of its slot strictly before it" +
                    (f" (its last change was a {OPS[sig['op']]} at L2 clock {sig['clock']})" if sig is not None else ""))
                continue
            fill = last(slot, (0, 5), lp(sig["clock"]))   # the acquire (or reacquire) that opened the fill
            lo = fill["clock"] - 1 if fill is not None else -1
            joins[g] = (slot, window(slot, lo, sig["clock"], (1,), (RESULT_WRITE, MOVER_WRITE, 6)))
        if f["slot"] != NEVER and result_slot is not None and not f["binding"] >> 15 & 1:
            what = f"command {f['command']}'s slot gate at KPU clock {f['slot']} (slot {result_slot})"
            held = last(result_slot, (0,), kp(f["slot"]))
            if held is not None:
                rel = last(result_slot, RESIDENCY, kp(f["slot"]) - 1)   # its last change strictly before the gate
                if rel is None or rel["op"] != 4:
                    bad("A27", f"{what}: the slot was acquired at L2 clock {held['clock']} and not released strictly "
                               "before it")
                else:
                    ready = last(result_slot, (1,), lp(rel["clock"]))
                    lo = ready["clock"] - 1 if ready is not None else -1
                    joins["slot"] = (result_slot, window(result_slot, lo, rel["clock"], (0,), READS_OUT))
        pace = max(f["order"], f["interval"])
        wait = f["fired"] - pace
        bound = [g for i, g in enumerate(GATES) if f["binding"] >> i & 1]
        if wait <= 0 or len(bound) != 1 or bound[0] not in joins:
            continue   # no bubble, a tie (removing one gate's stall frees nothing), or a gate with no bank join
        g = bound[0]
        slot, ix = joins[g]
        others = [f[h] for h in GATES if h != g and f[h] != NEVER]
        margin_ps = kp(f[g]) - kp(max(others)) if others else kp(f[g]) - kp(pace)
        ix = [i for i in ix if i not in credited]
        if not ix:
            continue
        lastx = max(ix, key=lambda i: (acc[i]["served"], i))   # the window's last access, and its queue
        queue = (acc[lastx]["client"], acc[lastx]["port"])
        qix = [i for i in ix if (acc[i]["client"], acc[i]["port"]) == queue]
        stall_l2 = sum(acc[i]["stalls"] for i in qix)
        if not stall_l2:
            continue
        stall_ps = stall_l2 * Pl[0] // Pl[1]
        got = max(0, min(stall_ps, margin_ps))
        credited.update(qix)
        credited_ps += got
        bubbles.append({"command": f["command"], "gate": g, "slot": slot, "wait": wait, "margin_ps": margin_ps,
                        "client": CLIENTS[queue[0]] if queue[0] < len(CLIENTS) else queue[0], "port": queue[1],
                        "accesses": qix, "stalls": stall_l2, "credited_ps": got})
    stalls_ps = stalls_total * Pl[0] // Pl[1]
    return {"bubbles": bubbles, "stalls": stalls_total, "stalls_ps": stalls_ps, "credited_ps": credited_ps,
            "hidden_ps": stalls_ps - credited_ps, "kpu_period_ps": Pk[0] / Pk[1]}


def _check_banks(rep, node, limit, whole):
    """A0 and A20-A23 on a version-6 node's banks stream, and A30-A31 on a grouped L2; the summary's banks line."""
    n, shape, counts = node["node"], [], defaultdict(int)
    acc = _banks(node["raw"]["banks"], shape)

    def bad(inv, msg):
        counts[inv] += 1
        rep.total += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    for msg in shape:
        bad("A0", msg)
    cm = node["meta"].get("counts") if isinstance(node["meta"].get("counts"), dict) else {}
    if "banks" in cm and cm["banks"] != len(acc):
        bad("A0", f"the manifest counts {cm['banks']} banks; the stream holds {len(acc)}")
    l2, stats = node["l2"], node["bank_stats"]
    if l2 is None:
        if acc:
            bad("A0", f"{len(acc)} bank accesses, and no l2: a node whose L2 was not observed records none")
        _finish(rep, n, counts, limit, None, "banks")
        return
    B, rps, slots = l2["banks"], l2["rows_per_slot"], l2["slots"]
    ports = (l2["read_ports"], l2["write_ports"])
    served = defaultdict(lambda: [0, 0])   # (bank, clock, kind) -> [accesses, accesses not of the first client]
    by_clock = defaultdict(list)
    sums = [{"reads": 0, "writes": 0, "stalls": 0, "waited": [0] * len(CLIENTS)} for _ in range(B)]
    for i, a in enumerate(acc):
        if i and a["served"] < acc[i - 1]["served"]:   # A0: in the order the L2 served them (one clock may serve several)
            bad("A0", f"access {i} was served at L2 clock {a['served']}, before access {i - 1}'s {acc[i - 1]['served']}: "
                      f"the stream is in service order")
        what = (f"access {i} ({CLIENTS[a['client']] if a['client'] < len(CLIENTS) else 'client ' + str(a['client'])} "
                f"of slot {a['slot']} row {a['row']}, served at L2 clock {a['served']})")
        # A22: a row of the L2, in its row's bank, and a client of its kind
        if a["client"] >= len(CLIENTS) or a["kind"] not in (0, 1) or a["kind"] != (a["client"] >= RESULT_WRITE):
            bad("A22", f"{what}: kind {a['kind']} and client {a['client']} disagree (reads 0-3, writes 4-6)")
            continue
        if a["slot"] >= slots or a["row"] >= rps:
            bad("A22", f"{what}: past the L2's {slots} slots of {rps} rows")
            continue
        want = l2["slot_groups"][a["slot"]] * l2["group"] + a["row"] % l2["group"] if "group" in l2 else \
            (a["slot"] * rps + a["row"] + (a["slot"] if l2["bank_skew"] else 0)) % B
        if a["bank"] != want:
            bad("A22", f"{what}: in bank {a['bank']}, not its row's bank {want}")
            continue
        if a["port"] >= l2["movers"] or (a["port"] and a["client"] not in (WRITEBACK_READ, MOVER_WRITE)):
            bad("A22", f"{what}: names BlockMover port {a['port']}; only a Move's write or a Writeback's read names "
                       f"one, of {l2['movers']}")
        # A21: its stalls fit its wait, and its last stall is one of its clocks
        if a["requested"] > a["served"]:
            bad("A21", f"{what}: requested at {a['requested']}, after it was served")
        elif a["stalls"] > a["served"] - a["requested"]:
            bad("A21", f"{what}: {a['stalls']} stalls in a wait of {a['served'] - a['requested']} clocks")
        elif (a["stalls"] == 0) != (a["last_stall"] == NEVER) or \
                (a["stalls"] and not a["requested"] <= a["last_stall"] < a["served"]):
            bad("A21", f"{what}: {a['stalls']} stalls, the last at {a['last_stall']}: not a clock of its wait "
                       f"[{a['requested']}, {a['served']})")
        elif a["stalls"] > a["last_stall"] - a["requested"] + 1:   # one stall a clock, from its request to its last
            bad("A21", f"{what}: {a['stalls']} stalls by L2 clock {a['last_stall']}, more than the "
                       f"{a['last_stall'] - a['requested'] + 1} clocks from its request at {a['requested']}")
        k = sums[a["bank"]]
        k["writes" if a["kind"] else "reads"] += 1
        k["stalls"] += a["stalls"]
        k["waited"][a["client"]] += a["stalls"]
        first = STREAMER_READ if a["kind"] == 0 else RESULT_WRITE
        s = served[(a["bank"], a["served"], a["kind"])]
        s[0] += 1
        s[1] += a["client"] != first
        by_clock[(a["bank"], a["served"], a["kind"])].append(i)
    if "group" in l2:   # A30-A31: Design B's bar (docs/plans/l2-bank-architecture.md §3.4, invariants 2 and 5)
        sg = l2["slot_groups"]
        for cid, c in sorted(node["commands"].items()):   # A30: a gemm's A and B in different groups
            sa, sb = c.get("operand_slots", (None, None))
            if sa is None or sa >= len(sg) or sb >= len(sg):   # past the L2: A27's unreadable record, not this
                continue
            if sg[sa] == sg[sb]:
                bad("A30", f"command {cid} reads A from L2 slot {sa} and B from slot {sb}, both in bank group {sg[sa]}: "
                           f"its two operands' rows meet in the group's {l2['group']} banks")
        for i, a in enumerate(acc):   # A31: the operand path never waits for a bank
            if a["client"] in (STREAMER_READ, MOVER_WRITE) and a["requested"] < a["served"]:
                bad("A31", f"access {i} ({CLIENTS[a['client']]} of slot {a['slot']} row {a['row']}, bank {a['bank']}) "
                           f"was requested at L2 clock {a['requested']} and served at {a['served']}: on a grouped L2 "
                           f"the Streamer's reads and the BlockMover's fills are served in the clock they are requested")
    # A20: no bank past its ports in a clock
    for (b, t, kind), (count, _) in sorted(served.items()):
        if count > ports[kind]:
            bad("A20", f"bank {b} served {count} {'writes' if kind else 'reads'} at L2 clock {t}, past its "
                       f"{ports[kind]} {'write' if kind else 'read'} port(s)")
    # A21: the stream sums to the counters
    for b in range(B):
        for f in ("reads", "writes", "stalls"):
            got, want = sums[b][f], stats[b][f]
            if (got != want) if whole else (got > want):
                bad("A21", f"bank {b}'s accesses hold {got} {f}; its counters say {want}" +
                    ("" if whole else " (a partial record holds no more than them)"))
        for c, (got, want) in enumerate(zip(sums[b]["waited"], stats[b]["waited"])):
            if (got != want) if whole else (got > want):
                bad("A21", f"bank {b}'s {CLIENTS[c]}s waited {got} clocks in the stream; its counters say {want}")
    # A23: the clock an access last waited, its bank's ports of its kind were all taken, the first client's by its own
    for i, a in enumerate(acc):
        if not a["stalls"] or a["last_stall"] == NEVER or a["client"] >= len(CLIENTS) or a["bank"] >= B or \
                a["kind"] not in (0, 1):   # A22's: no kind, no ports to check
            continue
        kind = a["kind"]
        count, others = served.get((a["bank"], a["last_stall"], kind), (0, 0))
        who = CLIENTS[a["client"]]
        if count < ports[kind]:
            bad("A23", f"access {i} ({who} of slot {a['slot']} row {a['row']}) waited for bank {a['bank']} at L2 clock "
                       f"{a['last_stall']}, when it served {count} of its {ports[kind]} {'write' if kind else 'read'} "
                       f"port(s)")
        elif a["client"] in (STREAMER_READ, RESULT_WRITE) and others:
            bad("A23", f"access {i} ({who} of slot {a['slot']} row {a['row']}) waited for bank {a['bank']} at L2 clock "
                       f"{a['last_stall']}, when {others} other client(s) took its ports: the {who}s go first")
    totals = [0] * len(CLIENTS)
    for k in sums:
        for c, w in enumerate(k["waited"]):
            totals[c] += w
    _finish(rep, n, counts, limit, {
        "accesses": len(acc), "reads": sum(k["reads"] for k in sums), "writes": sum(k["writes"] for k in sums),
        "stalls": sum(k["stalls"] for k in sums), "by_client": {CLIENTS[c]: w for c, w in enumerate(totals) if w},
        "banks": B, "busiest": max(range(B), key=lambda b: sums[b]["reads"] + sums[b]["writes"]) if B else None},
        "banks")


def _finish(rep, n, counts, limit, summary, key):
    for inv, c in counts.items():
        if c > limit:
            rep.bad(inv, n, f"... and {c - limit} more")
    for s in rep.summary:
        if s["node"] == n:
            s[key] = summary


class _Frames:
    """The PE frames a few clocks at a time: each decoded into {(row, col, loc): entry} when first asked for, and
    dropped once the checks have moved past it."""

    def __init__(self, raw, index, R, C, L):
        self.raw, self.index, self.R, self.C, self.L = raw, index, R, C, L
        self.cache = {}

    def __call__(self, t):
        f = self.cache.get(t)
        if f is None:
            f = {}
            w = self.index.get(t)
            if w is not None:
                for e in _pe_entries(self.raw, w, self.L):
                    if e["row"] < self.R and e["col"] < self.C and e["loc"] <= LOC_NORTH:   # the rest is A0's
                        f[(e["row"], e["col"], e["loc"])] = e
            self.cache[t] = f
        return f

    def keep_from(self, t):
        for k in [k for k in self.cache if k < t]:
            del self.cache[k]


def _check_node(rep, node, lo, hi, last, limit, rec_end, rec_cut, failed=False):
    n, R, C, D, L = node["node"], node["R"], node["C"], node["D"], node["L"]
    raw, shape = node["raw"], []
    rows = _rows(raw["rows"], shape, L)
    pes_index = _pes_index(raw["pes"], shape, L)
    width = CLOCK.size + (R + C) * LANE.size
    lanes_index = _lanes_index(raw["lanes"], width, shape)
    edges = _edges(raw["edges"], shape, L)
    words = _words(raw["words"], shape) if L.values else ()
    fires = _fires(raw["fires"], shape) if L.fires else []
    results = _results(raw["results"], shape) if L.receiver else []
    rwords = _rwords(raw["rwords"], shape) if L.receiver else []
    east = _east(raw["east"], shape) if L.east else []   # version 8 (#1001)
    fifos = _fifos(raw["fifos"], C, shape) if L.receiver else []
    counts = defaultdict(int)

    def bad(inv, msg):
        counts[inv] += 1
        rep.total += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    def inside(t):   # a complete clock: the checks use it
        return lo <= t < hi

    # A0: the shape. The streams' order, each record's clock, and every PE frame's entries (decoded once, kept not).
    for s in shape:
        bad("A0", s)
    counts_m = node["meta"].get("counts") if isinstance(node["meta"].get("counts"), dict) else {}
    commands = node["commands"]   # validated by load()
    sizes = ((("rows", len(rows)), ("pes_frames", len(pes_index)), ("lanes_frames", len(lanes_index)),
              ("edges", len(edges))) + ((("words", len(words)),) if L.values else ()) +
             ((("fires", len(fires)),) if L.fires else ()) +
             ((("results", len(results)), ("rwords", len(rwords)), ("fifos_frames", len(fifos))) if L.receiver else ()) +
             ((("east", len(east)),) if L.east else ()))
    for key, got in sizes:
        if key in counts_m and counts_m[key] != got:   # a stream lost whole, or cut, though its bytes are whole
            bad("A0", f"the manifest counts {counts_m[key]} {key}; the stream holds {got}")
    top_edge = EAST_OUT if L.east else NORTH_OUT   # the edges a record has: the east edge from version 8 (#1001)
    for e in edges:
        if e[1] > top_edge:
            bad("A0", f"an edge event at clock {e[0]} names edge {e[1]}, not one of a version-{node['L'].version} "
                      f"record's 0..{top_edge}")
        elif e[1] == EAST_OUT and e[2] >= R:
            bad("A0", f"an east edge event at clock {e[0]} names row {e[2]}, outside the array's {R} rows")
    prev = None   # the commands' steps: a node's commands fire in its calls' order, so their steps rise with the id
    for cid in sorted(commands):
        step = commands[cid].get("step")
        if step is None:
            continue
        if prev is not None and step <= prev[1]:
            bad("A0", f"command {cid} names step {step}, not after command {prev[0]}'s step {prev[1]}")
        prev = (cid, step)
    for name, clocks in (("pes", list(pes_index)), ("lanes", list(lanes_index)), ("edges", [e[0] for e in edges]),
                         ("fifos", [f[0] for f in fifos])):
        if clocks != sorted(clocks):
            bad("A0", f"{name} are not in clock order")
        for t in clocks:
            if not lo <= t <= last:
                bad("A0", f"a {name} record at clock {t}, outside the clocks recorded ({lo} to {last})")
    for w in rows if L.values else ():   # every written A, B or init row's words are in the words stream
        if w["side"] not in "ABI" or w["written"] == NEVER:
            continue
        if w["words_at"] == NEVER:
            bad("A11", f"row {w['index']} ({w['side']} lane {w['lane']} of command {w['command']}) was written and "
                       f"has no words")
        elif w["words_at"] + w["elements"] > len(words):
            bad("A0", f"row {w['index']}'s {w['elements']} words at {w['words_at']} run past the words stream's "
                      f"{len(words)}")
    # #1001: the rows a pass streams. Each of its lanes holds the row a stream wrote into it last, by the pass's fire:
    # row index -> (the pass, its fire clock). A stream's row nothing passes is held, and never leaves its lane.
    held, kind = {}, (lambda cid: commands.get(cid, {}).get("kind", "gemm"))
    passes = frozenset(c for c in commands if kind(c) == "pass")
    fired_at = {f["command"]: f["fired"] for f in fires}
    for pid in sorted(c for c in commands if kind(c) == "pass" and c in fired_at):
        for lane in commands[pid]["lanes"]:
            into = [w for w in rows if w["side"] == "A" and w["lane"] == lane and kind(w["command"]) == "stream"
                    and w["written"] != NEVER and w["written"] <= fired_at[pid]]
            if into:
                held[max(into, key=lambda w: w["written"])["index"]] = (pid, fired_at[pid])
    if L.fires:
        _check_fires(bad, fires, rows, commands, rec_end, rec_cut, {e[3] for e in edges}, failed, held)
    receiver_sum = None
    if L.receiver:
        receiver_sum = _check_receiver(bad, node, results, rwords, fifos, inside, rec_end, rec_cut, failed)
    if L.depths:
        _check_ports(bad, rows, results, rwords, {c for c in commands if kind(c) == "stream"}, held, east)
    if L.east:
        _check_east(bad, east, edges, commands, inside, rec_end, rec_cut, failed, node["receiver"])
    pes_view = memoryview(raw["pes"])
    for t, (at, count) in pes_index.items():   # the entries' places only: unpacked as tuples, not decoded into records
        seen, prev = set(), None
        for key in ((x[0], x[1], x[2]) for x in L.pe.iter_unpack(pes_view[at:at + count * L.pe.size])):
            row, col, loc = key
            if row >= R or col >= C or loc > LOC_NORTH:
                bad("A0", f"clock {t}: an entry at PE({row},{col}) location {loc}, outside the {R}x{C} array")
                continue
            if key in seen:
                bad("A0", f"clock {t}: PE({row},{col}) has location {loc} twice")
            seen.add(key)
            if prev is not None and key < prev:
                bad("A0", f"clock {t}: entries out of row-major, location order at PE({row},{col})")
            prev = key

    # The edges, indexed by clock: (edge, index) -> [(command, k_or_row)].
    by_clock = defaultdict(lambda: defaultdict(list))
    edge_value = {}   # version 2: (clock, edge, index, command, k_or_row) -> its value
    for e in edges:
        clock, edge, index, command, k_or_row = e[:5]
        by_clock[clock][(edge, index)].append((command, k_or_row))
        if L.values:
            edge_value[(clock, edge, index, command, k_or_row)] = e[6]

    def has_edge(t, edge, index, command, k_or_row):
        return (command, k_or_row) in by_clock.get(t, {}).get((edge, index), ())

    frame = _Frames(raw["pes"], pes_index, R, C, L)
    arith = Arith(node["values"]) if L.values else None   # version 2: A10 and A12 run in the same pass, on its frames

    def same(e, x, keys=("command", "k")):
        return x is not None and all(e[k] == x[k] for k in keys)

    def launched(f, i, j, command):   # PE(i, j) launches `command`'s result in frame f: its A is the command's last
        a = f.get((i, j, LOC_A))
        return a is not None and a["command"] == command and bool(a["flags"] & F_LAST)

    # A1-A5, clock by clock over every complete clock a frame or an edge names (a frame is written only when a PE holds
    # something, so an edge's destination clock may have none, and must be visited for the ingress checks).
    # The clock after each frame too: a frame with an open reduction's sum needs one next (A12; CodeRabbit on #1010), so
    # a whole frame lost there is visited, and its sum found not recorded.
    clocks = sorted({t for t in pes_index if inside(t)} | {t + 1 for t in pes_index if inside(t + 1)} |
                    {c + 1 for c in by_clock if inside(c + 1)} | {c for c in by_clock if inside(c)})
    last_row = {}
    for t in clocks:
        frame.keep_from(t - 1)
        cur, prv = frame(t), (frame(t - 1) if inside(t - 1) else None)
        nxt = frame(t + 1) if inside(t + 1) else None
        ev_prev = by_clock.get(t - 1, {}) if prv is not None else {}
        for (i, j, loc), e in cur.items():
            if loc == LOC_A:
                if prv is not None:   # A1 backward
                    ok = same(e, prv.get((i, j - 1, LOC_A))) if j > 0 else has_edge(t - 1, WEST, i, e["command"], e["k"])
                    if not ok:
                        bad("A1", f"clock {t}: A of command {e['command']} element {e['k']} at PE({i},{j}) came from "
                                  f"neither " + (f"PE({i},{j - 1})" if j > 0 else f"the west edge on row {i}") +
                                  f" in clock {t - 1}")
                if nxt is not None and j + 1 < C and not same(e, nxt.get((i, j + 1, LOC_A))):   # A1 forward
                    bad("A1", f"clock {t}: A of command {e['command']} element {e['k']} at PE({i},{j}) is not at "
                              f"PE({i},{j + 1}) in clock {t + 1}")
                b, acc = cur.get((i, j, LOC_B)), cur.get((i, j, LOC_ACC))   # A5
                padded = acc is not None and bool(acc["flags"] & F_PADDED)
                if kind(e["command"]) == "pass" and acc is not None and acc["command"] == e["command"]:
                    # #1001 step 4: a pass's element is no product; the PE keeps its accumulator as it was
                    bad("A5", f"clock {t}: PE({i},{j})'s accumulator is command {e['command']}'s, a pass's: a pass "
                              "makes no product, and keeps the accumulator as it was")
                elif padded and b is not None:
                    bad("A5", f"clock {t}: PE({i},{j})'s product is padded, but B of command {b['command']} element "
                              f"{b['k']} is there")
                elif not padded and not same(e, b) and not (b is None and kind(e["command"]) == "pass"):
                    bad("A5", f"clock {t}: at PE({i},{j}) A of command {e['command']} element {e['k']} meets "
                              + ("no B" if b is None else f"B of command {b['command']} element {b['k']}"))
            elif loc == LOC_B:
                if prv is not None:   # A2 backward
                    ok = same(e, prv.get((i - 1, j, LOC_B))) if i > 0 else has_edge(t - 1, NORTH_IN, j, e["command"], e["k"])
                    if not ok:
                        bad("A2", f"clock {t}: B of command {e['command']} element {e['k']} at PE({i},{j}) came from "
                                  f"neither " + (f"PE({i - 1},{j})" if i > 0 else f"the north edge on column {j}") +
                                  f" in clock {t - 1}")
                if nxt is not None and i + 1 < R and not same(e, nxt.get((i + 1, j, LOC_B))):   # A2 forward
                    bad("A2", f"clock {t}: B of command {e['command']} element {e['k']} at PE({i},{j}) is not at "
                              f"PE({i + 1},{j}) in clock {t + 1}")
            elif loc == LOC_NORTH:   # A3: a result passing north
                if e["origin"] <= i:
                    bad("A3", f"clock {t}: a result from PE row {e['origin']} passing north through row {i}")
                elif i + 1 >= R:
                    bad("A3", f"clock {t}: a result in the bottom row's north register, PE({i},{j}), from below the array")
                elif prv is not None:
                    below = prv.get((i + 1, j, LOC_NORTH))
                    if not same(e, below, ("command", "origin")) and \
                            not (e["origin"] == i + 1 and launched(prv, i + 1, j, e["command"])):
                        bad("A3", f"clock {t}: PE({i},{j})'s north register holds command {e['command']}'s result from "
                                  f"row {e['origin']}, which PE({i + 1},{j}) neither passed nor launched in clock {t - 1}")
            elif loc == LOC_INIT:   # A3: an init climbing
                if e["origin"] > i:
                    bad("A3", f"clock {t}: an init for row {e['origin']} at row {i}, below it: inits climb north")
                else:
                    if prv is not None:
                        ok = same(e, prv.get((i + 1, j, LOC_INIT)), ("command", "origin")) if i + 1 < R else \
                            has_edge(t - 1, SOUTH_IN, j, e["command"], e["origin"])
                        if not ok:
                            bad("A3", f"clock {t}: an init for row {e['origin']} at PE({i},{j}) came from neither "
                                      + (f"PE({i + 1},{j})" if i + 1 < R else f"the south edge on column {j}")
                                      + f" in clock {t - 1}")
                    if nxt is not None and e["origin"] < i and \
                            not same(e, nxt.get((i - 1, j, LOC_INIT)), ("command", "origin")):
                        bad("A3", f"clock {t}: an init for row {e['origin']} at PE({i},{j}) did not climb to "
                                  f"PE({i - 1},{j}) in clock {t + 1}")
        # A3 forward for results: one passing or launched short of the top passes the row above a clock later; one at
        # the top leaves the north edge in its clock.
        moving = []   # from the occupied entries only: a frame holds what is there
        for (i, j, loc), e in cur.items():
            if loc == LOC_NORTH and e["origin"] > i:
                moving.append((i, j, e["command"], e["origin"]))
            elif loc == LOC_A and e["flags"] & F_LAST:
                moving.append((i, j, e["command"], i))
        for i, j, command, origin in moving:
            if i == 0:
                if not has_edge(t, NORTH_OUT, j, command, origin):
                    bad("A3", f"clock {t}: command {command}'s result from row {origin} is at the top of column {j} and "
                              f"did not leave the north edge")
            elif nxt is not None:
                x = nxt.get((i - 1, j, LOC_NORTH))
                if x is None or (x["command"], x["origin"]) != (command, origin):
                    bad("A3", f"clock {t}: command {command}'s result from row {origin} at PE({i},{j}) did not pass "
                              f"PE({i - 1},{j}) in clock {t + 1}")
        # The edges' ingress: what entered in t-1 is at its first PE in t.
        for (edge, index), evs in ev_prev.items():
            for command, k_or_row in evs:
                if edge == WEST and not same({"command": command, "k": k_or_row}, cur.get((index, 0, LOC_A))):
                    bad("A1", f"clock {t}: A of command {command} element {k_or_row} entered the west edge on row "
                              f"{index} in clock {t - 1} and is not at PE({index},0)")
                elif edge == NORTH_IN and not same({"command": command, "k": k_or_row}, cur.get((0, index, LOC_B))):
                    bad("A2", f"clock {t}: B of command {command} element {k_or_row} entered the north edge on column "
                              f"{index} in clock {t - 1} and is not at PE(0,{index})")
                elif edge == SOUTH_IN and not same({"command": command, "origin": k_or_row},
                                                   cur.get((R - 1, index, LOC_INIT)), ("command", "origin")):
                    bad("A3", f"clock {t}: an init for row {k_or_row} of command {command} entered the south edge on "
                              f"column {index} in clock {t - 1} and is not at PE({R - 1},{index})")
        # The north edge's events in t: each was PE(0, j)'s (A3), in row order per column and command (A4).
        for (edge, j), evs in by_clock.get(t, {}).items():
            if edge != NORTH_OUT:
                continue
            for command, r in evs:
                top = cur.get((0, j, LOC_NORTH))
                passing = top is not None and (top["command"], top["origin"]) == (command, r)
                if not passing and not (r == 0 and launched(cur, 0, j, command)):
                    bad("A3", f"clock {t}: column {j} drove command {command}'s result from row {r} out of the north "
                              f"edge, which PE(0,{j}) neither passed nor launched")
                key = (j, command)
                if key in last_row and r <= last_row[key]:
                    bad("A4", f"clock {t}: column {j} drove command {command}'s row {r} out after its row {last_row[key]}")
                last_row[key] = r
        if L.east:   # A28 (#1001): a pass's element leaves its row's east edge in the clock it is at the row's last PE
            for (edge, i), evs in by_clock.get(t, {}).items():
                if edge != EAST_OUT:
                    continue
                for command, k in evs:
                    a = cur.get((i, C - 1, LOC_A))
                    if kind(command) != "pass":
                        bad("A28", f"clock {t}: command {command}'s element {k} left the east edge on row {i}, and "
                                   f"command {command} is no pass")
                    elif not same({"command": command, "k": k}, a):
                        bad("A28", f"clock {t}: command {command}'s element {k} left the east edge on row {i}, and is "
                                   f"not at PE({i},{C - 1})")
                    elif L.values and edge_value.get((t, EAST_OUT, i, command, k)) != a["value"]:
                        bad("A28", f"clock {t}: command {command}'s element {k} left the east edge on row {i} holding "
                                   f"{edge_value.get((t, EAST_OUT, i, command, k)):#x}, not PE({i},{C - 1})'s "
                                   f"{a['value']:#x}")
            for (i, j, loc), e in cur.items():
                if (loc == LOC_A and j == C - 1 and kind(e["command"]) == "pass"
                        and not has_edge(t, EAST_OUT, i, e["command"], e["k"])):
                    bad("A28", f"clock {t}: command {e['command']}'s element {e['k']}, a pass's, is at PE({i},{j}) and "
                               f"did not leave the east edge")
        if arith is not None:
            _values_at(bad, t, cur, prv, R, by_clock, edge_value, same, launched, arith, passes)

    # A6: the stream buffers, frame by frame over the complete clocks.
    lane_name = [f"A lane {m}" if m < R else f"B lane {m - R}" for m in range(R + C)]
    starts = {}   # (A lane, clock) -> the pass whose fire, the clock before, starts the row the lane holds (#1001)
    for w in rows:
        if w["index"] in held:
            starts[(w["lane"], held[w["index"]][1] + 1)] = held[w["index"]][0]
    start_at = [None] * (R + C)   # each lane's held row: the clock its pass starts it (None: no pass takes it)
    prev_t, prev, load_left = None, None, [None] * (R + C)
    written_at = defaultdict(dict)   # clock -> {lane: the row written into it}
    for w in rows:
        if w["side"] not in "AB":
            continue
        if w["lane"] >= (R if w["side"] == "A" else C):
            bad("A0", f"row {w['index']} names {w['side']} lane {w['lane']}, outside the array's "
                      f"{R if w['side'] == 'A' else C} {w['side']} lanes")
            continue
        if w["written"] != NEVER and inside(w["written"]):
            written_at[w["written"]][w["lane"] if w["side"] == "A" else R + w["lane"]] = w
    # #1001 (CodeRabbit on #1004): a stream's row written before the window and still held when it opens. The rows are
    # recorded whole, so the lane's last row before the window says what it holds, and when its pass starts it.
    before_window = {}   # A lane -> the row written into it last before the window's first clock
    for w in rows:
        if w["side"] == "A" and w["lane"] < R and w["written"] != NEVER and w["written"] < lo:
            if w["lane"] not in before_window or w["written"] > before_window[w["lane"]]["written"]:
                before_window[w["lane"]] = w
    for t in sorted(t for t in lanes_index if inside(t)):
        cur = _lane_frame(raw["lanes"], lanes_index[t], R + C)
        for m, l in enumerate(cur):
            name = lane_name[m]
            if prev is not None and prev[m]["left"] > 0 and prev_t + 1 < t:
                bad("A6", f"clock {prev_t + 1}: {name} held {prev[m]['left']} elements at clock {prev_t} and has no "
                          f"frame until clock {t}")
            if l["credit"] != (1 if l["left"] <= 1 else 0):
                bad("A6", f"clock {t}: {name} has {l['left']} elements left and {'holds' if l['credit'] else 'lacks'} "
                          f"its credit")
            if prev is not None and prev_t == t - 1:
                before = prev[m]
            elif t == lo:
                before = None   # the window's first clock: the clock before is not recorded
            else:
                before = {"left": 0}   # no frame: every buffer empty that clock
            if before is not None:
                if l["loaded"]:
                    if before["left"] > 1:
                        bad("A6", f"clock {t}: {name} was written with {before['left']} elements still to stream (no credit)")
                    elif before["left"] == 1:   # a seamless write: the write clock streams the old row's last
                        if l["streamed_k"] == 0xFFFF:   # whether or not the old row's length is known (#844)
                            bad("A6", f"clock {t}: {name} was written seamlessly and streamed no element, not the old "
                                      f"row's last")
                        elif load_left[m] is not None and l["streamed_k"] != load_left[m] - 1:
                            bad("A6", f"clock {t}: {name} was written seamlessly and streamed element "
                                      f"{l['streamed_k']}, not the old row's last, element {load_left[m] - 1}")
                elif (before["left"] > 0 and m < R and kind(before["command"]) == "stream"
                      and load_left[m] == before["left"]):
                    # #1001: a stream's row, held, nothing of it streamed. It stays as it is, or its pass starts it the
                    # clock after its fire: the lane then names the pass and streams element 0.
                    # Held only until its pass's start clock, and started at it (the local review of step 2).
                    begin = start_at[m]
                    still = ((begin is None or t < begin) and
                             (l["command"], l["left"], l["streamed_k"]) == (before["command"], before["left"], 0xFFFF))
                    taken = (t == begin and starts.get((m, t)) == l["command"] and l["left"] + 1 == before["left"]
                             and l["streamed_k"] == 0)
                    if not (still or taken):
                        bad("A6", f"clock {t}: {name} held command {before['command']}'s row of {before['left']} "
                                  f"elements and holds command {l['command']}, {l['left']} left, streaming "
                                  f"{'none' if l['streamed_k'] == 0xFFFF else l['streamed_k']}: a held row stays, or "
                                  f"its pass starts it")
                elif before["left"] > 0:
                    if l["command"] != before["command"]:   # a row keeps its command until the next write
                        bad("A6", f"clock {t}: {name} streamed command {before['command']}'s row and holds command "
                                  f"{l['command']}, with no write")
                    if l["left"] + 1 != before["left"]:
                        bad("A6", f"clock {t}: {name} went from {before['left']} to {l['left']} elements left while streaming")
                    elif l["streamed_k"] == 0xFFFF:
                        bad("A6", f"clock {t}: {name} streamed but names no element")
                    elif load_left[m] is not None and l["streamed_k"] != load_left[m] - before["left"]:
                        bad("A6", f"clock {t}: {name} streamed element {l['streamed_k']}, not element "
                                  f"{load_left[m] - before['left']} of the {load_left[m]} it was written")
                elif l["left"] > 0:   # empty the clock before, and no write: nothing can appear
                    bad("A6", f"clock {t}: {name} holds {l['left']} elements, empty the clock before and not written")
            if l["loaded"]:
                load_left[m] = l["left"]   # the row's elements, as written: element k streams when left falls to n-1-k
            elif before is None:
                load_left[m] = None
                w = before_window.get(m)
                if (w is not None and kind(w["command"]) == "stream" and l["command"] == w["command"]
                        and l["left"] == w["elements"] and l["streamed_k"] == 0xFFFF):   # held, nothing streamed
                    load_left[m] = w["elements"]
                    start_at[m] = held[w["index"]][1] + 1 if w["index"] in held else None
        for m, w in written_at.pop(t, {}).items():
            start_at[m] = held[w["index"]][1] + 1 if w["index"] in held else None
            l = cur[m]
            if not l["loaded"]:
                bad("A6", f"clock {t}: a row was written into {lane_name[m]}, whose frame shows no write")
            elif (l["command"], l["left"]) != (w["command"], w["elements"]):
                bad("A6", f"clock {t}: {lane_name[m]} was written with row {w['index']} (command {w['command']}, "
                          f"{w['elements']} elements), and its frame holds command {l['command']}, {l['left']} left")
        prev_t, prev = t, cur
    for t, ms in sorted(written_at.items()):   # a write in a clock with no lane frame at all
        for m in sorted(ms):
            bad("A6", f"clock {t}: a row was written into {lane_name[m]}, and the lanes stream has no frame for it")
    if prev is not None:
        for m in range(R + C):
            if prev[m]["left"] > 0 and prev_t + 1 < hi:
                bad("A6", f"clock {prev_t + 1}: {lane_name[m]} held {prev[m]['left']} elements at clock {prev_t} and "
                          f"has no frame after it")

    # A18 (version 5): the stream buffers are as deep as the array's sides, and no row is deeper than its side's.
    if node.get("depths") is not None:
        da, db = node["depths"]
        if (da, db) != (R, C):
            bad("A18", f"the stream buffers are {da} (A) and {db} (B) deep, not the array's {R} rows and {C} columns")
        for w in rows:
            if w["side"] in "AB" and w["elements"] > (da if w["side"] == "A" else db):
                bad("A18", f"row {w['index']} ({w['side']} lane {w['lane']} of command {w['command']}) holds "
                           f"{w['elements']} elements, deeper than its stream buffer's {da if w['side'] == 'A' else db}")

    # A19: every element into the west or north edge at tau.x of its boundary point plus its command's one offset.
    if node.get("schedule") is not None:
        tau, u = node["schedule"]["tau"], node["schedule"]["u"]
        if u != (0, 0, 1):
            bad("A19", f"the record's map, tau = {tau}, u = {u}, does not hold C: A crosses the west edge and B the "
                       f"north only under a map whose u is (0, 0, 1)")
        else:
            seen = defaultdict(list)   # command -> [(offset, clock, edge, lane, k)]
            for e in edges:
                clock, edge, index, command, k = e[:5]
                if kind(command) == "pass":   # its elements enter at its fire + 2 + k (A8), not by the map (#1001)
                    continue
                if edge == WEST:
                    seen[command].append((clock - (tau[0] * index + tau[2] * k), clock, edge, index, k))
                elif edge == NORTH_IN:
                    seen[command].append((clock - (tau[1] * index + tau[2] * k), clock, edge, index, k))
            for command, entries in sorted(seen.items()):
                freq = defaultdict(int)   # not `counts`: bad() keeps its tally there
                for off, *_ in entries:
                    freq[off] += 1
                offset = min(freq, key=lambda o: (-freq[o], o))   # the most common; the earliest on a tie
                for off, clock, edge, index, k in entries:
                    if off != offset:
                        side, axis, skew = ("A", "west", tau[0]) if edge == WEST else ("B", "north", tau[1])
                        bad("A19", f"command {command}: {side} lane {index}'s element {k} entered the {axis} edge at "
                                   f"clock {clock}, not {offset + skew * index + tau[2] * k} (offset {offset} + tau.x "
                                   f"= {skew} x {index} + {tau[2]} x {k}, tau = {tau})")

    # A7, A8, A9: the rows, recorded whole: a clock they record is checked wherever it falls. A lane's rows of a command
    # are its vectors in turn: a row's first element is element k0 of the reduction, k0 its earlier rows' elements.
    k_before = defaultdict(int)   # (side, lane, command) -> the elements of the rows before
    for w in rows:
        k0 = 0
        if w["side"] in "AB":
            key = (w["side"], w["lane"], w["command"])
            k0 = k_before[key]
            k_before[key] += w["elements"]
        ident = f"row {w['index']} ({w['side']} lane {w['lane']} of command {w['command']})"
        written, due = w["written"], w["issued"] + D
        if written == NEVER:   # never written: only a row whose write clock the record does not reach
            if due < hi:
                bad("A7", f"{ident} read at {w['issued']} and never written, though the record runs past its write "
                          f"clock {due}")
            continue
        if written != due:
            bad("A7", f"{ident} read at {w['issued']} and written at {written}, not {D} clocks after ({due})")
        if w["returned"] == NEVER or w["returned"] > written:   # the write needs the row back, wherever it falls
            bad("A7", f"{ident} written at clock {written} before it was back from L2 (returned "
                      f"{'never' if w['returned'] == NEVER else w['returned']})")
        if w["flags"] & R_COPY and w["returned"] != w["issued"]:
            bad("A7", f"{ident} is a copy, which reads nothing, but returned at {w['returned']} after its read at "
                      f"{w['issued']}")
        if w["side"] in "AB" and kind(w["command"]) == "stream":
            own = commands[w["command"]]
            if own["side"] is not None and (w["side"], w["lane"]) != (own["side"], own["lane"]):   # #1001: its command names the lane it holds
                bad("A8", f"{ident}: its stream, command {w['command']}, holds its row in {own['side']} lane "
                          f"{own['lane']}, not {w['side']} lane {w['lane']}")
        if w["side"] in "AB" and kind(w["command"]) == "stream" and w["index"] not in held:
            # #1001: a stream's row no pass took is held: it never leaves its lane
            if w["first_out"] != NEVER or w["last_out"] != NEVER:
                bad("A8", f"{ident}: a stream's row no pass took left its lane (first {w['first_out']}, last "
                          f"{w['last_out']}): a held row streams only for its pass")
        elif w["side"] in "AB":
            # A held row streams the clock after its pass fires, under the pass's command, from its element 0 (#1001)
            start, by, k0 = ((held[w["index"]][1], held[w["index"]][0], 0) if w["index"] in held
                             else (written, w["command"], k0))
            for what, got, want in (("first", w["first_out"], start + 1),
                                    ("last", w["last_out"], start + w["elements"])):
                if (got != NEVER and got != want) or (got == NEVER and want < hi):
                    bad("A8", f"{ident}: its {what} element left at {'no clock' if got == NEVER else got}, not "
                              f"{want} (" + (f"its pass, command {by}, fired at {start}" if by != w["command"]
                                              else f"written at {written}") + f", {w['elements']} elements)")
            edge = WEST if w["side"] == "A" else NORTH_IN
            for k in range(w["elements"]):
                t = start + 2 + k
                if inside(t) and not has_edge(t, edge, w["lane"], by, k0 + k):
                    bad("A8", f"{ident}: element {k0 + k} did not enter the {'west' if edge == WEST else 'north'} edge "
                              f"on lane {w['lane']} at clock {t}")
                elif inside(t) and L.values and w["words_at"] != NEVER and w["words_at"] + k < len(words):
                    got, want = edge_value[(t, edge, w["lane"], by, k0 + k)], words[w["words_at"] + k]
                    if got != want:
                        bad("A11", f"{ident}: element {k0 + k} entered its edge at clock {t} holding {got:#x}, not the "
                                   f"row's word {k}, {want:#x}")
        elif w["side"] == "I":
            width = commands.get(w["command"], {}).get("b_lanes")
            if width is not None and w["elements"] != width:   # one word per active B column
                bad("A9", f"{ident}: {w['elements']} words, but its command has {width} active B columns")
            t = written + 1
            if inside(t):
                for j in range(width if width is not None else w["elements"]):
                    if not has_edge(t, SOUTH_IN, j, w["command"], w["lane"]):
                        bad("A9", f"{ident}: word {j} did not enter the south edge on column {j} at clock {t}")
                    elif L.values and w["words_at"] != NEVER and w["words_at"] + j < len(words):
                        got, want = edge_value[(t, SOUTH_IN, j, w["command"], w["lane"])], words[w["words_at"] + j]
                        if got != want:
                            bad("A11", f"{ident}: word {j} entered the south edge at clock {t} holding {got:#x}, not "
                                       f"the row's word {want:#x}")
            if w["first_out"] != written or w["last_out"] != written:
                bad("A9", f"{ident}: an init row leaves at once, in its write clock {written}; the record says "
                          f"{w['first_out']} to {w['last_out']}")

    for inv, c in counts.items():
        if c > limit:
            rep.bad(inv, n, f"... and {c - limit} more")

    # The summary: the narrowest slack over every row that read L2; per A and B lane, seamless writes and bubbles.
    lanes_sum, slacks = {}, []
    for w in rows:
        if w["written"] == NEVER or w["returned"] == NEVER:
            continue
        if not w["flags"] & R_COPY:
            slacks.append(w["written"] - w["returned"])
        if w["side"] not in "AB":
            continue
        s = lanes_sum.setdefault((w["side"], w["lane"]), {"rows": 0, "slack": None, "seamless": 0, "bubbles": 0,
                                                          "bubble_clocks": 0, "last": None})
        s["rows"] += 1
        slack = w["written"] - w["returned"]
        s["slack"] = slack if s["slack"] is None else min(s["slack"], slack)
        s["seamless"] += bool(w["flags"] & R_SEAMLESS)
        if s["last"] is not None and w["first_out"] != NEVER and w["first_out"] > s["last"] + 1:
            s["bubbles"] += 1
            s["bubble_clocks"] += w["first_out"] - s["last"] - 1
        if w["last_out"] != NEVER:
            s["last"] = w["last_out"]
    waits = _waits(fires)
    rep.summary.append({
        "node": n, "rows": len(rows), "pes_frames": len(pes_index), "lanes_frames": len(lanes_index),
        "edges": len(edges), "narrowest_slack": min(slacks) if slacks else None,
        "seamless": sum(s["seamless"] for s in lanes_sum.values()),
        "bubbles": sum(s["bubbles"] for s in lanes_sum.values()),
        "bubble_clocks": sum(s["bubble_clocks"] for s in lanes_sum.values()),
        "values": arith.describe() if arith else "none (a version-1 record)",
        "fires": len(fires) if L.fires else None, "waits": waits, "receiver": receiver_sum,
        "lanes": {f"{side}{lane}": {k: v for k, v in s.items() if k != "last"}
                  for (side, lane), s in sorted(lanes_sum.items())},
    })


def _check_fires(bad, fires, rows, commands, end, cut, crossed, failed=False, held_rows=None):
    """A13 and A14 on a version-3 node's fires. `end`: the run's first unexecuted clock, or with `failed` (the manifest
    records a failure) the clock it failed in, which ran up to the component that threw: a fire in it is the run's
    (CodeRabbit on #882), and its rows, read the next clock, are not; `cut`: the clock the recording stopped (None: it
    did not); `crossed`: the commands whose elements crossed the array's edges. Fires and rows are recorded whole,
    whatever the clock window, until the recording stops."""
    prev = None
    for i, f in enumerate(fires):
        cid = f["command"]
        what = f"command {cid}'s fire (clock {f['fired']})"
        if f["fired"] > end or (f["fired"] == end and not failed):   # A13: a clock the run executed, the recording reached
            bad("A13", f"{what} is at or after the run's end, clock {end}, the first it did not execute")
        elif cut is not None and f["fired"] > cut:   # the cut's own clock may be partly recorded
            bad("A13", f"{what} is after the clock the recording stopped, {cut}")
        if cid != i:   # A13: one fire per command, in the order they fire, from command 0
            bad("A13", f"fire {i} names command {cid}: the commands fire in id order, one each")
        if prev is not None and f["fired"] <= prev:
            bad("A13", f"{what} is not after the previous command's, at {prev}")
        want = 0 if prev is None else prev + 1
        if f["order"] != want:
            bad("A13", f"{what}: its order gate is {f['order']}, not {want}, the clock after the previous fire")
        prev = f["fired"]
        spec = commands.get(cid, {}).get("gates")
        if spec is None:
            bad("A13", f"{what}: the manifest has no command {cid}")
            continue
        present = {g for g in GATES if f[g] != NEVER}
        if present != spec["have"]:
            bad("A13", f"{what} has the gates {sorted(present)}; command {cid} has {sorted(spec['have'])}")
        late = [g for g in present if f[g] > f["fired"]]
        if late:
            bad("A13", f"{what}: {', '.join(late)} held after it fired: a command fires only once every gate holds")
        held = [f[g] for g in present]
        if held and max(held) != f["fired"]:
            bad("A13", f"{what}: its gates all held by clock {max(held)}, and it did not fire until {f['fired']}")
        binding = sum(1 << GATES.index(g) for g in present if f[g] == f["fired"])
        if f["binding"] & ~G_MERGE != binding:
            bad("A13", f"{what}: its binding gates are {_gate_names(f['binding'])}, not the ones that held at its fire "
                       f"clock, {_gate_names(binding)}")
        if bool(f["binding"] & G_MERGE) != spec["merge"]:
            bad("A13", f"{what}: its merge bit says {bool(f['binding'] & G_MERGE)}; command {cid}'s result merge is "
                       f"{spec['merge']}")
    fired = {f["command"]: f["fired"] for f in fires}
    first = {}
    for w in rows:   # a row's read is recorded with the row, so its issue clock is always a clock
        if w["issued"] != NEVER:
            first[w["command"]] = min(first.get(w["command"], w["issued"]), w["issued"])
    for cid in sorted(crossed - set(fired)):   # A14: a command whose elements entered the array fired first
        bad("A14", f"command {cid}'s elements crossed the array's edges, and it has no fire")
    for cid, t in sorted(first.items()):   # A14: a command's first row is read the clock after it fires
        if cid not in fired:
            bad("A14", f"command {cid} read rows from clock {t} and has no fire")
        elif t != fired[cid] + 1:
            bad("A14", f"command {cid}'s first row was read at clock {t}, not {fired[cid] + 1}, the clock after its fire")
    # And forward: every command reads a row (an operand's, an init's or a copy), so a fire whose read clock the run
    # executed, before the recording stopped, has its first row recorded.
    lanes_held = defaultdict(set)   # a pass -> the lanes holding a stream's row at its fire (#1001)
    held_by = defaultdict(list)     # a pass -> the rows it starts
    for w in rows:
        if w["index"] in (held_rows or {}):
            lanes_held[held_rows[w["index"]][0]].add(w["lane"])
            held_by[held_rows[w["index"]][0]].append(w)
    for f in fires:   # A13: a pass's a gate is its lanes held, the first clock as the head: max(order, its last write)
        rs = held_by.get(f["command"])
        if commands.get(f["command"], {}).get("kind") == "pass" and rs and f["a"] != NEVER:
            want = max(f["order"], max(w["written"] for w in rs))
            if f["a"] != want:
                bad("A13", f"command {f['command']}, a pass: its a gate is clock {f['a']}, not {want}, the first clock "
                           f"as the head that its lanes all held their rows (order {f['order']}, the last written at "
                           f"{max(w['written'] for w in rs)})")
    for cid, t in sorted(fired.items()):
        if commands.get(cid, {}).get("kind") == "pass":   # A14: a pass reads no row; each of its lanes holds one
            empty = [m for m in commands[cid]["lanes"] if m not in lanes_held[cid]]
            if empty:
                bad("A14", f"command {cid}, a pass, fired at clock {t} with A lane(s) {empty} holding no stream's row")
            for w in held_by.get(cid, []):   # each its k elements, as the machine requires
                if w["elements"] != commands[cid]["k"]:
                    bad("A14", f"command {cid}, a pass of {commands[cid]['k']} elements, starts row {w['index']} (A "
                               f"lane {w['lane']}) of {w['elements']}")
            continue
        read = t + 1
        if cid not in first and read < end and (cut is None or read < cut):
            bad("A14", f"command {cid} fired at clock {t} and no row of it was read at {read}, a clock the run executed "
                       f"and the record holds")


def _check_receiver(bad, node, results, rwords, fifos, inside, end, cut, failed=False):
    """A15 to A17 on a version-4 node's receiving buffer. Returns the summary's receiver entry (None: no Combiner
    observed). Words and result rows are recorded whole; the FIFO frames in the window, so A16 checks complete clocks."""
    C, commands, meta = node["C"], node["commands"], node["receiver"]
    if meta is None:
        if results or rwords or fifos:
            bad("A0", "the node records a receiving buffer, and its manifest's receiver is null")
        return None
    depth = meta["fifo_depth"]

    def ran(t):
        """Whether clock `t` is one the run executed and the recording reached: words and result rows are recorded
        whole, whatever the window, so their clocks are bounded by the run, not the window. `end` is the first clock
        the run did not execute; a run that failed executed it up to the component that threw (as A13 has it)."""
        return (t < end or (t == end and failed)) and (cut is None or t <= cut)

    clocks = [w["clock"] for w in rwords]
    if clocks != sorted(clocks):
        bad("A0", "rwords are not in clock order")
    for t in clocks:
        if not ran(t):
            bad("A0", f"a result word at clock {t}, a clock the run did not execute or the recording did not reach "
                      f"(end {end}, stopped {cut})")
    for r in results:
        for k in ("first_in", "whole", "written"):
            if r[k] != NEVER and not ran(r[k]):
                bad("A0", f"result row {r['row']} of command {r['command']}: its {k} clock {r[k]} is one the run did "
                          f"not execute or the recording did not reach (end {end}, stopped {cut})")
    def row_of_tile(r):
        c = commands.get(r["command"])
        return c is not None and not c.get("vector", True) and r["row"] < c.get("a_lanes", 0)

    for r in results:
        if r["phase"] > 1:
            bad("A0", f"result row {r['row']} of command {r['command']} is phase {r['phase']}, not 0 or 1")
        elif not row_of_tile(r):
            bad("A0", f"result row {r['row']} of command {r['command']}: not a row of an array tile of the node")
    results = [r for r in results if r["phase"] <= 1 and row_of_tile(r)]
    def placed(w):
        """Whether word `w` is on a column and phase of the node, for an array command, in a row of its tile, and, a
        useful word, in a column of its tile (a padded one is past them)."""
        c = commands.get(w["command"])
        if w["col"] >= C or w["phase"] > 1 or c is None or c.get("vector", True) or w["row"] >= c.get("a_lanes", 0):
            return False
        # a padded word is past its tile's columns; a useful one, in them (CodeRabbit on #901)
        return w["col"] >= c.get("b_lanes", 0) if w["flags"] & RW_PADDED else w["col"] < c.get("b_lanes", 0)

    for w in rwords:
        if not placed(w):
            bad("A0", f"a result word at clock {w['clock']} on column {w['col']}, phase {w['phase']}, for row "
                      f"{w['row']} of command {w['command']}: not a column, phase and row of an array tile of the node")
    rwords = [w for w in rwords if placed(w)]
    frame_clocks = [t for t, _ in fifos]
    if len(set(frame_clocks)) != len(frame_clocks):
        bad("A0", "fifos has two frames of one clock")
    for _, occ in fifos:
        if any(v > depth for v in occ):
            bad("A16", f"a phase FIFO holds {max(occ)} words, past the receiver's depth of {depth}")

    def cols(cid):
        return commands[cid].get("b_lanes", 0)

    def rows_of(cid):
        return commands[cid].get("a_lanes", 0)

    # A15: each row's words, and its result row.
    words = defaultdict(list)
    for w in rwords:
        if not w["flags"] & RW_PADDED:
            words[(w["command"], w["row"])].append(w)
    seen = set()
    for r in results:
        key = (r["command"], r["row"])
        what = f"result row {r['row']} of command {r['command']}"
        if r["command"] not in commands or commands[r["command"]].get("vector", True):
            bad("A0", f"{what}: not an array command of the node")
            continue
        if key in seen:
            bad("A15", f"{what} is recorded twice")
        seen.add(key)
        ws = words.get(key, [])
        if not ws:
            bad("A15", f"{what} has no words")
            continue
        if r["first_in"] != min(w["clock"] for w in ws):
            bad("A15", f"{what}'s first word came at {min(w['clock'] for w in ws)}, not its first_in {r['first_in']}")
        other = sorted({w["phase"] for w in ws} - {r["phase"]})
        if other:
            bad("A15", f"{what} is phase {r['phase']}, and words of it are phase {other}")
        got = sorted(w["col"] for w in ws)
        if r["whole"] != NEVER:
            if got != list(range(cols(r["command"]))):
                bad("A15", f"{what} is whole at {r['whole']} with words from columns {got}, not one from each of its "
                           f"tile's {cols(r['command'])}")
            elif r["whole"] != max(w["clock"] for w in ws):
                bad("A15", f"{what} is whole at {r['whole']}; its last column's word came at "
                           f"{max(w['clock'] for w in ws)}")
        elif len(got) >= cols(r["command"]):
            bad("A15", f"{what} has its {cols(r['command'])} columns' words and is never whole")
        if r["written"] != NEVER:
            if r["whole"] == NEVER:
                bad("A15", f"{what} was written at {r['written']} and was never whole")
            elif r["written"] < r["whole"]:
                bad("A15", f"{what} was written at {r['written']}, before it was whole at {r['whole']}")
    for key in sorted(set(words) - seen):
        bad("A15", f"row {key[1]} of command {key[0]} has words in the receiver and no result row")
    by_cmd, by_clock = defaultdict(list), defaultdict(list)
    for r in results:
        if r["written"] != NEVER:
            by_cmd[r["command"]].append((r["written"], r["row"]))
            by_clock[r["written"]].append(r)
    for t, rs in sorted(by_clock.items()):   # one array row a clock goes to the L2 (CodeRabbit on #901)
        if len(rs) > 1:
            bad("A15", f"clock {t}: {len(rs)} result rows written ("
                       + ", ".join(f"row {r['row']} of command {r['command']}" for r in rs[:4]) + "); one goes a clock")
    for cid, ws in sorted(by_cmd.items()):
        # A tile's rows go in row order from row 0, each the next: the rows written are a prefix (CodeRabbit on #901).
        order = [row for _, row in sorted(ws)]
        if order != list(range(len(order))):
            bad("A15", f"command {cid}'s rows are written in the order {order[:8]}, not row order from row 0")

    # A16: the occupancy, from the words in and the rows out, in the complete clocks.
    ins, outs = defaultdict(lambda: [0] * (2 * C)), defaultdict(lambda: [0] * (2 * C))
    for w in rwords:
        if not w["flags"] & RW_PADDED:
            ins[w["clock"]][2 * w["col"] + w["phase"]] += 1
    for r in results:
        if r["written"] != NEVER and r["command"] in commands:
            for j in range(min(cols(r["command"]), C)):
                outs[r["written"]][2 * j + r["phase"]] += 1
    frames = dict(fifos)
    zero = [0] * (2 * C)
    clocks = set(frames) | set(ins) | set(outs) | {t + 1 for t, occ in fifos if any(occ)}
    for t in sorted(clocks):
        if not (inside(t) and inside(t - 1)):
            continue
        prev, now = frames.get(t - 1, zero), frames.get(t, zero)
        want = [p + i - o for p, i, o in zip(prev, ins.get(t, zero), outs.get(t, zero))]
        if now != want:
            k = next(i for i in range(2 * C) if now[i] != want[i])
            bad("A16", f"clock {t}: column {k // 2}'s phase-{k % 2} FIFO holds {now[k]}; it held {prev[k]}, took "
                       f"{ins.get(t, zero)[k]} and gave {outs.get(t, zero)[k]}, so {want[k]}")

    # A17: each column's words of one phase, one tile at a time in row order, the tiles in program order; one parity.
    parity = None
    seq = {}
    for w in rwords:
        par = (w["clock"] + w["col"] + w["phase"]) & 1
        if parity is None:
            parity = par
        elif par != parity:
            bad("A17", f"a word of phase {w['phase']} reached column {w['col']} at clock {w['clock']}: its clock, "
                       f"column and phase have the other parity from the record's first word")
        key = (w["col"], w["phase"])
        cur = (w["command"], w["row"])
        prev = seq.get(key)
        ok = (cur[1] == 0) if prev is None else (
            (cur[0] == prev[0] and cur[1] == prev[1] + 1) or
            (prev[1] + 1 == rows_of(prev[0]) and cur[1] == 0 and cur[0] > prev[0]))
        if not ok:
            bad("A17", f"column {w['col']}'s phase-{w['phase']} words go from "
                       + (f"row {prev[1]} of command {prev[0]}" if prev else "nothing") +
                       f" to row {cur[1]} of command {cur[0]} at clock {w['clock']}: not one tile at a time in row order")
        seq[key] = cur
    waits = [r["written"] - r["whole"] for r in results if r["written"] != NEVER and r["whole"] != NEVER]
    return {"rows": len(results), "words": len(rwords), "phases": sorted({r["phase"] for r in results}),
            "waited_rows": sum(1 for x in waits if x > 0), "max_wait": max(waits) if waits else None,
            "fifo_max": max((max(occ) for _, occ in fifos), default=0), "fifo_depth": depth}


def _gate_names(bits):
    names = [g for i, g in enumerate(GATES) if bits >> i & 1]
    return "+".join(names) if names else "none"


def _waits(fires):
    """Each command's wait past its own pace (the later of its order and interval gates: the clock the L1 credit let
    it go), by the gates that bound it: {"commands", "clocks", "by": {gates: [commands, clocks]}}. None for a record
    without fires."""
    if not fires:
        return None
    out = {"commands": 0, "clocks": 0, "by": {}}
    for f in fires:
        wait = f["fired"] - max(f["order"], f["interval"])
        if wait <= 0:
            continue
        key = _gate_names(f["binding"] & ~G_MERGE)
        out["commands"] += 1
        out["clocks"] += wait
        by = out["by"].setdefault(key, [0, 0])
        by[0] += 1
        by[1] += wait
    return out


def _check_mac(bad, what, cur, prv, i, j, a, acc, arith):
    """A12 for one product: the accumulator `acc` after A `a` is its start plus (+-A) x B. The start is the sum held
    the clock before; on a reduction's first product, zero or its init: in C-in, or (an init that reaches its PE in
    the product's clock, latched and spent within it) in the init register, for this row."""
    start = None
    if a["flags"] & F_FIRST:
        start = 0
        if a["flags"] & F_INIT and not acc["flags"] & F_PADDED:
            cin, init = cur.get((i, j, LOC_CIN)), cur.get((i, j, LOC_INIT))
            if cin is not None and cin["command"] == a["command"]:
                start = cin["value"]
            elif init is not None and init["command"] == a["command"] and init["origin"] == i:
                start = init["value"]
            else:   # the array holds one or the other for such a product: a record with neither is inconsistent
                bad("A12", f"{what} product of command {a['command']} element {a['k']} starts a reduction from an "
                           f"init, but neither its C-in nor its init register holds that init")
                return
    elif prv is not None and (i, j, LOC_ACC) in prv:
        start = prv[(i, j, LOC_ACC)]["value"]
    if start is None or not arith.ok:
        return
    b = cur.get((i, j, LOC_B))
    has_b = b is not None and not acc["flags"] & F_PADDED
    want = arith.mac(start, a["value"], b["value"] if has_b else 0, bool(a["flags"] & F_NEGATE), has_b)
    if not arith.same(acc["value"], want):
        bad("A12", f"{what} accumulator after command {a['command']} element {a['k']} holds {acc['value']:#x}, not "
                   f"{want:#x}: {start:#x} + {'-' if a['flags'] & F_NEGATE else ''}{a['value']:#x} x "
                   + (f"{b['value']:#x}" if has_b else "no B (padded)"))


def _values_at(bad, t, cur, prv, R, by_clock, edge_value, same, launched, arith, passes=frozenset()):
    """A10 and A12 at complete clock t (frame `cur`; `prv` the clock before's, None when it is not complete): each
    value is the one its element came with, and each product's sum is the MAC of what the PE held. `passes`: the pass
    commands, whose elements are no products (#1001 step 4)."""
    def at_edge(tt, edge, index, command, k):
        return edge_value.get((tt, edge, index, command, k))

    # A12: an open reduction's accumulator stays recorded through a clock with no product, a pass's element included:
    # the PE keeps it (CodeRabbit on #1010). Its last product (F_LAST) closes it.
    if prv is not None:
        for (i, j, loc), was in prv.items():
            if loc != LOC_ACC or (i, j, LOC_ACC) in cur:
                continue
            closed = (i, j, LOC_A) in prv and not was["flags"] >> 5 & 3 >= 2 and was["flags"] & F_LAST
            a = cur.get((i, j, LOC_A))
            if not closed and (a is None or a["command"] in passes):
                bad("A12", f"clock {t}: PE({i},{j})'s accumulator held command {was['command']}'s sum in clock "
                           f"{t - 1}, its reduction open, and is not recorded" +
                    (f" while a pass's element (command {a['command']}) is there" if a is not None else ""))

    for (i, j, loc), e in cur.items():
        what = f"clock {t}: PE({i},{j})'s"
        if loc == LOC_A and e["command"] not in passes:   # A12: every product has its accumulator entry, holding
            acc = cur.get((i, j, LOC_ACC))                  # the MAC of what the PE held
            if acc is None or (acc["command"], acc["k"]) != (e["command"], e["k"]):
                bad("A12", f"{what} product of command {e['command']} element {e['k']} has no accumulator entry"
                           + ("" if acc is None else f" (it names command {acc['command']} element {acc['k']})"))
            else:
                _check_mac(bad, what, cur, prv, i, j, e, acc, arith)
        elif loc == LOC_ACC:   # A12: between products, the sum held, a pass's element no product
            a = cur.get((i, j, LOC_A))
            if (a is None or a["command"] in passes) and prv is not None and (i, j, LOC_ACC) in prv \
                    and prv[(i, j, LOC_ACC)]["value"] != e["value"]:
                bad("A12", f"{what} accumulator holds {e['value']:#x} between products, after "
                           f"{prv[(i, j, LOC_ACC)]['value']:#x} in clock {t - 1}")
            continue
        if prv is None:
            continue
        src = None   # the value the element came with, from where its identity says it came
        if loc == LOC_A:
            x = prv.get((i, j - 1, LOC_A)) if j > 0 else None
            src = (x["value"] if same(e, x) else None) if j > 0 else at_edge(t - 1, WEST, i, e["command"], e["k"])
        elif loc == LOC_B:
            x = prv.get((i - 1, j, LOC_B)) if i > 0 else None
            src = (x["value"] if same(e, x) else None) if i > 0 else at_edge(t - 1, NORTH_IN, j, e["command"], e["k"])
        elif loc == LOC_INIT:
            x = prv.get((i + 1, j, LOC_INIT)) if i + 1 < R else None
            src = (x["value"] if same(e, x, ("command", "origin")) else None) if i + 1 < R else \
                at_edge(t - 1, SOUTH_IN, j, e["command"], e["origin"])
        elif loc == LOC_CIN:   # pending from the clock before, or latched from this row's init in the init register
            x, y = prv.get((i, j, LOC_CIN)), prv.get((i, j, LOC_INIT))
            if x is not None and x["command"] == e["command"]:
                src = x["value"]
            elif y is not None and y["command"] == e["command"] and y["origin"] == i:
                src = y["value"]
            else:   # neither, in a complete clock before: its value came from nowhere, and A12 would start from it (#857)
                bad("A10", f"{what} C-in of command {e['command']} holds {e['value']:#x}, but in clock {t - 1} it "
                           f"held no C-in of that command and its init register no init for row {i}")
                continue
        elif loc == LOC_NORTH and i + 1 < R:
            x = prv.get((i + 1, j, LOC_NORTH))
            if same(e, x, ("command", "origin")):
                src = x["value"]
            elif e["origin"] == i + 1 and launched(prv, i + 1, j, e["command"]) and (i + 1, j, LOC_ACC) in prv:
                src = prv[(i + 1, j, LOC_ACC)]["value"]
        if src is not None and src != e["value"]:
            bad("A10", f"{what} {LOC_NAMES[loc]} of command {e['command']} holds {e['value']:#x}, not the "
                       f"{src:#x} it came with")
    for (edge, j), evs in by_clock.get(t, {}).items():   # A10: what leaves the north edge
        if edge != NORTH_OUT:
            continue
        for command, r in evs:
            top, src = cur.get((0, j, LOC_NORTH)), None
            if top is not None and (top["command"], top["origin"]) == (command, r):
                src = top["value"]
            elif r == 0 and launched(cur, 0, j, command) and (0, j, LOC_ACC) in cur:
                src = cur[(0, j, LOC_ACC)]["value"]
            got = edge_value[(t, NORTH_OUT, j, command, r)]
            if src is not None and src != got:
                bad("A10", f"clock {t}: command {command}'s result from row {r} left column {j} holding {got:#x}, "
                           f"not PE(0,{j})'s {src:#x}")


def main():
    ap = argparse.ArgumentParser(description="Check an aflow bundle against the PE-array dataflow invariants.")
    ap.add_argument("bundle")
    ap.add_argument("--json", "-j", action="store_true", help="machine-readable output")
    ap.add_argument("--summary", "-s", action="store_true", help="each lane's slack, seamless writes and bubbles")
    ap.add_argument("--verbose", "-v", action="store_true", help="every violation, not the first 20 per invariant")
    args = ap.parse_args()
    try:
        rec = load(args.bundle)
    except Unreadable as e:
        print(f"aflow_check: cannot read {args.bundle}: {e}", file=sys.stderr)
        sys.exit(2)
    rep = check(rec, limit=10**9 if args.verbose else 20)
    ok = not rep.violations
    if args.json:
        out = {"bundle": args.bundle, "passed": ok, "checked": rep.checked, "not_checked": rep.not_checked,
               "total": rep.total, "violations": rep.violations}
        if args.summary:
            out["summary"] = rep.summary
        print(json.dumps(out, indent=1))
    else:
        m = rec["manifest"]
        trunc = f", truncated at clock {m['truncated_at']}" if m.get("truncated_at") is not None else ""
        print(f"aflow_check: {args.bundle} ({len(rec['nodes'])} node(s), end {m.get('end')}{trunc})")
        print(f"  checked {' '.join(rep.checked)}")
        for why in rep.not_checked:
            print(f"  not checked: {why}")
        if args.summary:
            for s in rep.summary:
                print(f"  node {s['node']}: {s['rows']} rows, narrowest slack {s['narrowest_slack']}, "
                      f"{s['seamless']} seamless writes, {s['bubbles']} bubbles ({s['bubble_clocks']} clocks); "
                      f"values {s['values']}")
                w = s.get("waits")
                if w is not None:
                    by = ", ".join(f"{g} {c} ({t})" for g, (c, t) in sorted(w["by"].items(), key=lambda x: -x[1][1]))
                    print(f"    {s['fires']} fires; {w['commands']} waited past their interval, {w['clocks']} clocks"
                          + (f": {by}" if by else ""))
                k = s.get("banks")
                if k is not None:
                    by = ", ".join(f"{c} {w}" for c, w in sorted(k["by_client"].items(), key=lambda x: -x[1]))
                    print(f"    banks: {k['accesses']} accesses ({k['reads']} reads, {k['writes']} writes) on {k['banks']} "
                          f"banks; {k['stalls']} bank-conflict clocks" + (f": {by}" if by else ""))
                k = s.get("slots")
                if k is not None:
                    by = ", ".join(f"{o} {c}" for o, c in k["by_op"].items() if c)
                    held = ", ".join(f"{sl} {st}" for sl, st in k["held_at_end"].items()) or "none"
                    print(f"    slots: {k['operations']} operations ({by}); held at the end: {held}")
                k = s.get("causes")
                if k is not None:
                    kc = lambda ps: f"{ps / k['kpu_period_ps']:g}"
                    by = defaultdict(lambda: [0, 0])
                    for b in k["bubbles"]:
                        by[b["gate"]][0] += 1
                        by[b["gate"]][1] += b["credited_ps"]
                    parts = ", ".join(f"{g} {c} ({kc(ps)})" for g, (c, ps) in sorted(by.items(), key=lambda x: -x[1][1]))
                    print(f"    bank waits: {k['stalls']} L2 stall clocks ({kc(k['stalls_ps'])} KPU clocks); "
                          f"{kc(k['credited_ps'])} of them are {len(k['bubbles'])} bubble(s)' cause" +
                          (f" ({parts})" if parts else "") + f", {kc(k['hidden_ps'])} hidden")
                r = s.get("receiver")
                if r is not None:
                    print(f"    receiver: {r['rows']} result rows ({r['words']} words, phases {r['phases']}); "
                          f"{r['waited_rows']} waited for the L2, at most {r['max_wait']} clocks; FIFOs held at most "
                          f"{r['fifo_max']} of {r['fifo_depth']}")
                if args.verbose:
                    for lane, v in s["lanes"].items():
                        print(f"    {lane}: {v['rows']} rows, slack {v['slack']}, {v['seamless']} seamless, "
                              f"{v['bubbles']} bubbles")
        for v in rep.violations:
            print(f"  {v['invariant']}  node {v['node']}: {v['message']}")
        shown = sum(1 for v in rep.violations if not v["message"].startswith("... and "))
        print("  PASS" if ok else f"  FAIL: {rep.total} violation(s)" +
              (f" ({shown} shown; --verbose shows every one)" if shown < rep.total else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
