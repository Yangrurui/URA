"""Proof obligations over integers/reals, plus bounded checks on production constants.

UNSAT means there is no counterexample under the stated hypotheses. A SAT result
is accepted only for a deliberately stronger or historical false claim. See
INVARIANTS.md for the correspondence to tensor operations and its limits.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import torch
import z3 as z

from ura.bench.mismatch_env import command_age
from ura.interfaces import (
    HISTORY_OLD_INDICES,
    HISTORY_OLD_OFFSETS,
    HISTORY_RECENT_INDICES,
    HISTORY_RECENT_OFFSETS,
    NUM_SLOTS,
)
from ura.model.wav_transformer import BLOCK_MASK_7X7, WAVConfig, WAVTransformer


def check(name, assumptions, claim, *, counterexample=False):
    solver = z.Solver()
    solver.set(timeout=15000)
    solver.add(*assumptions)
    if solver.check() != z.sat:
        raise AssertionError(f"{name}: assumptions contradictory or undecided")
    solver.add(z.Not(claim))
    result = solver.check()
    expected = z.sat if counterexample else z.unsat
    if result != expected:
        reason = solver.reason_unknown() if result == z.unknown else str(solver.model()) if result == z.sat else ""
        raise AssertionError(f"{name}: expected {expected}, got {result} {reason}")
    record = dict(name=name, premises="sat", negation=str(result), assume=list(map(str, assumptions)), claim=str(claim))
    if counterexample:
        model = solver.model()
        record["witness"] = {str(k): str(model[k]) for k in model}
    return record


def indexing():
    start, frame, end, offset = z.Ints("start frame end offset")
    domain = [0 <= start, start < end, start <= frame, frame <= end, 0 <= offset, offset <= 33]
    future = z.If(frame + offset <= end, frame + offset, end)
    yield check("clip inclusive bounds", domain, z.And(start <= future, future <= end, future >= frame))
    yield check("clip preserves valid frames", domain + [frame + offset <= end], future == frame + offset)
    yield check("unclamped clip is isolated", domain, frame + offset <= end, counterexample=True)
    length, tick = z.Ints("length tick")
    yield check("last legal transition", [length >= 2, tick >= 0], (tick < length - 1) == (tick + 1 < length))
    yield check(
        "length frames allow length transitions",
        [length >= 2, tick == length - 1],
        tick + 1 < length,
        counterexample=True,
    )
    cap, head, a, b = z.Ints("capacity head a b")
    valid = [cap >= 1, head >= 0, head < cap, 0 <= a, a < cap]
    physical = lambda t: z.If(head + t >= cap, head + t - cap, head + t)
    yield check("ring image in bounds", valid, z.And(physical(a) >= 0, physical(a) < cap))
    yield check("ring injection", valid + [0 <= b, b < cap, a != b], physical(a) != physical(b))
    age, h, k, j = z.Ints("episode_age history horizon index")
    valid = [h >= 1, k >= 1, k <= end, age >= k + 1, 0 <= j, j < h + k]
    lower = z.If(end - age + 1 < 0, 0, end - age + 1)
    raw = end - k - h + 1 + j
    padded = z.If(raw < lower, lower, raw)
    yield check("left padding cannot enter another episode", valid, z.And(lower <= padded, padded <= end))
    yield check("anchor and future never padded", valid + [j >= h - 1], padded == end - k + j - h + 1)
    yield check("exactly k plus one rows suffice", [k > 0, length == k + 1, end == length - 1], end - k == 0)
    yield check("stale replay has current spec", [age > 0, a != b], a == b, counterexample=True)
    # After rotation the visible prefix is empty. Every append stores the new
    # spec at ptr. The tail beyond the visible prefix need not be overwritten.
    buf = z.Array("spec_at", z.IntSort(), z.IntSort())
    size, ptr, lane, spec = z.Ints("size ptr lane spec")
    domain = [cap >= 1, 0 <= size, size <= cap, 0 <= ptr, ptr < cap, z.Or(size == cap, ptr == size)]
    visible = z.And(lane >= 0, lane < size)
    yield check("rotation hides every prior spec", domain + [size == 0], z.Not(visible))
    next_size = z.If(size < cap, size + 1, size)
    next_ptr = z.If(ptr + 1 == cap, 0, ptr + 1)
    yield check("until full pointer equals size", domain, z.Or(next_size == cap, next_ptr == next_size))
    induction = z.Implies(visible, z.Select(buf, lane) == spec)
    yield check(
        "appending preserves the current spec on visible slots",
        domain + [induction, lane >= 0, lane < next_size], z.Select(z.Store(buf, ptr, spec), lane) == spec,
    )


def budgets():
    rounds, width, base, remainder, i = z.Ints("rounds width base remainder i")
    valid = [rounds > 0, width > 0, base > 0, 0 <= remainder, remainder < rounds]
    # Induction on the number of completed rounds. Remainder counts ticks, not lanes.
    used = lambda k: k * base + z.If(k < remainder, k, remainder)
    total = (rounds * base + remainder) * width
    yield check("budget base", valid, used(0) == 0)
    yield check(
        "budget induction", valid + [i >= 0, i < rounds], used(i + 1) == used(i) + base + z.If(i < remainder, 1, 0)
    )
    yield check(
        "budget prefix bounded",
        valid + [i >= 0, i <= rounds],
        z.And(used(i) >= 0, used(i) <= rounds * base + remainder),
    )
    yield check("budget exact final transition count", valid, used(rounds) * width == total)
    yield check(
        "independent nearest rounding never overspends",
        [rounds == 3, width == 1, remainder == 2, base > 0],
        rounds * (base + 1) <= total,
        counterexample=True,
    )
    rows, episodes, n = z.Ints("rows episodes transitions_in_episode")
    yield check(
        "one extra terminal per episode",
        [rows >= 2 * episodes, episodes >= 0, n > 0],
        (rows + n + 1) - (episodes + 1) == (rows - episodes) + n,
    )
    yield check(
        "direct partial vector consumes only retained lanes", [0 < n, n < width], n == width, counterexample=True
    )


def algebra():
    x, y, dx, shift = z.Reals("root ref drift shift")
    yield check("XY anchor preserves subsequent drift", [shift == x - y], x + dx - (y + shift) == dx)
    yield check("reward-only anchor agrees with policy", [x != y, shift == x - y], y == y + shift, counterexample=True)
    u, v, scale = z.Reals("action velocity scale")
    yield check("positive-scale native round trip", [scale >= z.RealVal("1e-8")], u * scale / scale == u)
    yield check(
        "arbitrarily tiny scale is invertible",
        [scale > 0, scale < z.RealVal("1e-8"), u == 1],
        u * scale / z.RealVal("1e-8") == u,
        counterexample=True,
    )
    dz, prev = z.Reals("deadband previous")
    new = z.If(x - prev > dz, x - dz, z.If(x - prev < -dz, x + dz, prev))
    yield check("backlash projection", [dz >= 0], z.And(z.Abs(x - new) <= dz, z.Abs(new - prev) <= z.Abs(x - prev)))
    yield check("backlash deadband stability", [dz >= 0, z.Abs(x - prev) <= dz], new == prev)
    mu = (u + v) / 2
    yield check("equal batch total variance", [], ((u - mu) ** 2 + (v - mu) ** 2) / 2 == (u**2 + v**2) / 2 - mu**2)
    yield check(
        "rank-local variance equals global variance",
        [u == -1, v == 1],
        (u**2 + v**2) / 2 - mu**2 == 0,
        counterexample=True,
    )
    a, b, c, d, tail = z.Reals("a b c d tail")
    yield check("GAE affine map composition", [], a + b * (c + d * tail) == (a + b * c) + (b * d) * tail)
    yield check("GAE terminal cuts all suffixes", [b == 0], a + b * (c + d * tail) == a)
    cont, done, active, cut = z.Reals("cont done active clip_end")
    valid = [0 <= cont, cont <= 1, 0 <= done, done <= 1, z.Or(active == 0, active == 1), z.Or(cut == 0, cut == 1)]
    survive = cont * (1 - done)
    next_active = active * (1 - cut)
    yield check("survival induction", valid, z.And(0 <= survive, survive <= cont))
    yield check(
        "first truncation allocates surviving mass once",
        valid,
        survive * active * cut + survive * next_active == survive * active,
    )
    yield check("truncation is absorbing", valid + [z.Or(cut == 1, active == 0)], next_active == 0)
    yield check("hard fall removes future reward and bootstrap", valid + [done == 1], survive == 0)
    lam, reward, gamma = z.Reals("lambda reward gamma")
    td = reward + gamma * (1 - done) * ((1 - lam) * u + lam * tail)
    yield check("TD terminal is reward", [done == 1], td == reward)
    yield check("TD final target independent of lambda", [u == tail], td == reward + gamma * (1 - done) * u)


def storage_and_evaluation():
    width, left, lane, tick = z.Ints("width remaining lane tick")
    valid = [width > 0, lane >= 0, lane < width, left > 0]
    remaining = z.If(left >= width, left - width, 0)
    eligible = lane < left
    close_for_budget = z.And(eligible, lane >= remaining)
    yield check(
        "last retained row in a vector lane", valid, close_for_budget == z.And(lane < left, lane + width >= left)
    )
    yield check(
        "stable sorting keeps per-lane time", valid + [tick >= 0], tick * width + lane < (tick + 1) * width + lane
    )
    length, fall = z.Ints("length fall")
    domain = [length >= 2, tick >= 0, fall >= 0]
    alive = z.And(tick < length - 1, tick <= fall)
    following = z.And(alive, tick != fall, tick + 1 < length - 1)
    yield check(
        "alive prefix includes the falling transition",
        domain,
        following == z.And(tick + 1 < length - 1, tick + 1 <= fall),
    )
    yield check(
        "late falls cannot invalidate a completed shorter clip",
        domain + [fall >= length - 1],
        z.Not(z.And(alive, tick == fall)),
    )
    frames, steps = z.Ints("alive_steps required_steps")
    error, scale = z.Reals("max_error length_scale")
    valid = [steps > 0, frames > 0, frames <= steps, error >= 0, scale > 0]
    success = z.And(frames >= steps, error <= scale / 2, fall >= steps)
    yield check("success implies full completion", valid, z.Implies(success, frames == steps))
    yield check(
        "completion alone implies success", valid + [frames == steps, fall == steps], success, counterexample=True
    )
    # An old implementation patched an empty mask in place, manufacturing one frame.
    yield check(
        "fabricating a frame preserves failure",
        [steps == 1, frames == 0, fall == 1, scale == 1, error == 0],
        success == z.substitute(success, (frames, z.IntVal(1))),
        counterexample=True,
    )
    n, k = z.Ints("episode_rows horizon")
    yield check(
        "strict length test admits every valid window", [n >= 2, k >= 1, n >= k + 1], n > k + 1, counterexample=True
    )
    x, y, translation = z.Reals("frame_start frame_end offset")
    yield check("per-clip velocity ignores constant translation", [], (y + translation) - (x + translation) == y - x)
    yield check(
        "differencing across clip boundary is translation invariant",
        [translation != 0],
        (y + translation) - x == y - x,
        counterexample=True,
    )


def consensus():
    n, used, valid = z.Ints("ranks active finite")
    domain = [n >= 1, used >= 0, used <= n, valid >= 0, valid <= n]
    consensus = z.And(valid == n, z.Or(used == 0, used == n))
    yield check("every mixed gradient layout is rejected", domain + [0 < used, used < n], z.Not(consensus))
    yield check("one invalid norm vetoes averaging", domain + [valid < n], z.Not(consensus))
    joined = z.And(valid + 1 == n + 1, z.Or(used == 0, used == n + 1))
    yield check("adding inactive rank preserves unanimous absence", domain + [used == 0], joined == consensus)
    yield check(
        "mixed layout remains mixed after adding a rank",
        domain + [0 < used, used < n],
        z.And(0 < used, used + 1 < n + 1),
    )
    x, y, bound = z.Reals("local_gradient next_gradient max_norm")
    yield check(
        "average of clipped scalar gradients is bounded",
        [bound >= 0, z.Abs(x) <= bound, z.Abs(y) <= bound],
        z.Abs((x + y) / 2) <= bound,
    )
    first, second, mean = z.Reals("rank1_mean rank2_mean pooled_mean")
    yield check(
        "between-rank variance restores pooled second moment",
        [mean == (first + second) / 2],
        (x - first**2 + y - second**2 + (first - mean) ** 2 + (second - mean) ** 2) / 2 == (x + y) / 2 - mean**2,
    )
    yield check(
        "averaging rank means tolerates unequal counts",
        [first == 1, second == 4],
        (first + second) / 2 == (first + 2 * second) / 3,
        counterexample=True,
    )


def trajectory():
    start, length, h, k, t, j = z.Ints("start rows history horizon anchor j")
    valid = [start >= 0, length >= 2, h >= 1, k >= 0, 0 <= t, t < length - z.If(k == 0, 1, k)]
    yield check("all anchors have successors", valid, z.And(t + 1 < length, t + k < length))
    raw = start + t + j - h + 1
    padded = z.If(raw < start, start, raw)
    yield check(
        "packed history never crosses a boundary",
        valid + [0 <= j, j < h],
        z.And(start <= padded, padded <= start + t),
    )
    yield check(
        "the j-th action has an in-episode label",
        valid + [0 <= j, j < k],
        z.And(start <= start + t + j, start + t + j + 1 < start + length),
    )
    yield check(
        "sampling all rows skips terminal actions",
        [length >= 2, 0 <= t, t < length], t + 1 < length, counterexample=True,
    )
    previous, current = z.Reals("saved_sensor reused_sensor")
    store = z.Array("store", z.IntSort(), z.RealSort())
    a, b = z.Ints("snapshot_slot logger_slot")
    changed = z.Store(z.Store(store, a, previous), b, current)
    yield check("disjoint snapshot survives logger writes", [a != b], z.Select(changed, a) == previous)
    yield check(
        "detach alone protects the snapshot", [a == b, previous != current],
        z.Select(changed, a) == previous, counterexample=True,
    )
    reset, done = z.Bools("reset done")
    tick, end = z.Ints("tick end")
    legal = [0 <= tick, tick < end, done == (tick + 1 == end)]
    following = z.If(reset, 0, tick + 1)
    yield check("reset before the next action", legal + [reset == done], z.And(0 <= following, following < end))
    yield check("omitting a reset stays in bounds", legal + [z.Not(reset)], following < end, counterexample=True)
    age, generation = z.Ints("age generation")
    next_age = z.If(done, 0, age + 1)
    next_gen = z.If(done, generation + 1, generation)
    yield check("age zero marks a new episode", [age >= 0], (next_age == 0) == (next_gen != generation))
    yield check("action continuity respects reset", [age >= 0], z.Implies(next_age > 0, next_age == age + 1))


def numerical():
    # IEEE binary32, round-to-nearest ties-to-even. Distinguish the real
    # identities from their machine counterparts using concrete operands.
    x, y, w = z.FPs("x y w", z.Float32())
    add = lambda a, b: z.fpAdd(z.RNE(), a, b)
    operands = [x == z.FPVal(-(2**24), z.Float32()), y == -x, w == z.FPVal(1, z.Float32())]
    yield check(
        "FP32 rebracketing preserves a sum", operands,
        z.fpEQ(add(add(x, y), w), add(x, add(y, w))), counterexample=True,
    )
    zero = z.FPVal(0, z.Float32())
    product = z.fpMul(z.RNE(), zero, x)
    finite = [z.Not(z.fpIsNaN(x)), z.Not(z.fpIsInf(x))]
    yield check("zero masks every finite FP32 value", finite, z.fpEQ(product, zero))
    yield check("zero masks NaN", [z.fpIsNaN(x)], z.fpEQ(product, zero), counterexample=True)
    yield check("zero masks infinity", [z.fpIsInf(x)], z.fpEQ(product, zero), counterexample=True)


def schedules():
    slot, count = z.Ints("slot count")
    domain = [slot >= 0, count > 0]
    # Within a permutation, distinct offsets imply distinct robot IDs.
    delta = z.Int("delta")
    yield check(
        "a complete cycle visits distinct offsets", domain + [0 < delta, delta < count],
        slot % count != (slot + delta) % count,
    )
    yield check("cycling repeats exactly after a permutation", domain, (slot + count) % count == slot % count)
    weight, low, high, cosine = z.Reals("warmup_weight floor peak cosine")
    ordered = [low >= 0, high >= low]
    warmup = low + (high - low) * weight
    rate = low + (high - low) * (1 + cosine) / 2
    yield check("linear warmup is bounded", ordered + [0 <= weight, weight <= 1], z.And(low <= warmup, warmup <= high))
    yield check("cosine schedule is bounded", ordered + [-1 <= cosine, cosine <= 1], z.And(low <= rate, rate <= high))
    yield check("warmup to cosine is continuous", ordered + [weight == 1, cosine == 1], warmup == rate)
    start, q, r, stride, step = z.Ints("resume quotient remainder stride step")
    valid = [start == q * stride + r, q >= 0, stride > 0, r >= 0, r < stride]
    first = (q + 1) * stride
    yield check("absolute rotation is strictly after resume", valid, z.And(start < first, first <= start + stride))
    distance = step - q * stride
    yield check(
        "interior updates are within one stride of the previous boundary",
        valid + [step > start, step < first], z.And(distance > 0, distance < stride),
    )
    distance, multiple = z.Ints("distance multiple")
    yield check(
        "no absolute boundary is skipped",
        [stride > 0, distance > 0, distance < stride], distance != multiple * stride,
    )
    yield check(
        "ceil of duration counts all absolute epochs",
        valid + [stride >= 2, start == 0, step == stride],
        (step - start + stride - 1) / stride == 1 + step / stride,
        counterexample=True,
    )


def initialization():
    before, change = z.Reals("nominal_physics hidden_change")
    fixed, policy_active, value_active, aux_active = z.Bools("fixed policy value sysid")
    physical = z.If(fixed, before, before + change)
    yield check("freezing before first reset preserves nominal physics", [fixed], physical == before)
    yield check(
        "freezing only after reset restores nominal physics",
        [z.Not(fixed), change != 0], physical == before, counterexample=True,
    )
    yield check(
        "a critic-only update leaves the actor trainable",
        [z.Not(policy_active), value_active, z.Not(aux_active)], policy_active, counterexample=True,
    )
    margin, gap = z.Reals("pair_margin pair_gap")
    yield check(
        "clearing geom arrays also clears explicit contact pairs",
        [margin > 0, gap > 0], z.And(margin == 0, gap == 0), counterexample=True,
    )
    row, other = z.Bools("terminal_pair_in_expected_cell pair_in_other_cell")
    yield check("a document-wide match certifies a cell", [z.Or(row, other)], row, counterexample=True)


def training_adjoint():
    # A single destination receives at most one nonzero contribution. Model
    # an accumulator that flushes subnormal values separately from IEEE add.
    x = z.FP("incoming", z.Float32())
    zero = z.FPVal(0, z.Float32())
    finite = [z.Not(z.fpIsNaN(x)), z.Not(z.fpIsInf(x))]
    added = z.fpAdd(z.RNE(), zero, x)
    flushed = z.If(z.fpIsSubnormal(added), zero, added)
    yield check("IEEE add into an empty slot preserves finite gradients", finite, z.fpEQ(added, x))
    yield check("flushing preserves normal gradients", [z.fpIsNormal(x)], z.fpEQ(flushed, x))
    yield check("flushing preserves all finite gradients", [x == z.FPVal(2.0**-127, z.Float32())],
                z.fpEQ(flushed, x), counterexample=True)

    time, other, steps, row, col, width = z.Ints("time other steps row col width")
    valid = [0 <= time, time < steps, 0 <= row, row < width]
    index = time * width + row
    yield check("time-major critic index in bounds", valid, z.And(index >= 0, index < steps * width))
    yield check("later critic steps cannot overwrite earlier rows",
                valid + [time < other, other < steps, 0 <= col, col < width], index < other * width + col)


def role_transitions():
    with torch.random.fork_rng(devices=[]):
        model = WAVTransformer()
    groups = (model.context_parameters, model.world_model_parameters, model.action_parameters,
              model.value_parameters, model.aux_sysid_parameters)
    roles = [list(group()) for group in groups]
    params = [p for role in roles for p in role]
    assert len(set(params)) == len(params) and set(params) == set(model.parameters())
    assert list(model.calibration_parameters()) == roles[0] + roles[1]
    assert list(model.calibration_parameters(False)) == roles[1]
    flags = list(product([False, True], repeat=len(roles)))
    for previous, target in product(flags, repeat=2):
        model.set_role_trainable(*previous)
        model.set_role_trainable(*target)
        assert all(p.requires_grad == enabled for role, enabled in zip(roles, target) for p in role)
    return dict(combinations=len(flags)**2, distinct_parameters=len(params), elements=model.parameter_counts())


def geometry():
    x, y, c, s = z.Reals("x y cos sin")
    yield check(
        "planar rotation preserves squared error",
        [c * c + s * s == 1],
        (c * x - s * y) ** 2 + (s * x + c * y) ** 2 == x * x + y * y,
    )
    yield check("heading columns are perpendicular", [], c * (-s) + s * c == 0)
    length = z.Real("heading_norm_squared")
    n = length + z.RealVal("0.000001")
    yield check("smoothed heading contracts", [length >= 0], z.And(length / n >= 0, length / n < 1))
    yield check("smoothed heading is exactly orthonormal", [length == 1], length / n == 1, counterexample=True)
    mask = z.Real("active")
    yield check("mask is a projection", [z.Or(mask == 0, mask == 1)], mask * mask * x == mask * x)
    yield check(
        "inactive finite slot has zero loss and derivative",
        [mask == 0],
        z.And(mask * (x - y) ** 2 == 0, 2 * mask * (x - y) == 0),
    )
    # Scatter followed by gather can be checked locally because injectivity prevents
    # every other write from changing the selected cell.
    slots = z.Array("slots", z.IntSort(), z.RealSort())
    i, j = z.Ints("i j")
    mapped = z.Store(z.Store(slots, i, x), j, y)
    domain = [0 <= i, i < NUM_SLOTS, 0 <= j, j < NUM_SLOTS]
    yield check("other slot writes preserve the native value", domain + [i != j], z.Select(mapped, i) == x)
    yield check(
        "duplicate slot mapping is lossless", domain + [i == j, x != y], z.Select(mapped, i) == x, counterexample=True
    )
    mot, brake, force, raw = z.Reals("motoring braking force_limit raw_torque")
    upper = z.If(mot < force, mot, force)
    lower = -z.If(brake < force, brake, force)
    applied = z.If(raw < lower, lower, z.If(raw > upper, upper, raw))
    yield check(
        "symmetric motor envelope respects force limit",
        [mot >= 0, brake >= 0, force >= 0],
        z.And(-force <= applied, applied <= force, lower <= applied, applied <= upper),
    )


def partial_results():
    length, short, long = z.Ints("transitions short long")
    ordered = [0 < short, short < long, length >= 0]
    scored = z.Or(length >= long, z.And(length < long, length >= short))
    yield check("short diagnostic is reported exactly when supported", ordered, scored == (length >= short))
    yield check("long window suffices to decide every metric", ordered + [short == 8, long == 32, length == 24],
                (length >= long) == (length >= short), counterexample=True)

    dest, draft, data = z.Ints("destination draft new_contents")
    files = z.Array("files", z.IntSort(), z.IntSort())
    written = z.Store(files, draft, data)
    accepted = z.Bool("accepted")
    published = z.If(accepted, z.Store(written, dest, written[draft]), written)
    expected = z.If(accepted, data, files[dest])
    yield check("isolated draft and atomic replacement", [draft != dest], published[dest] == expected)
    yield check("writing in place preserves rejected output", [draft == dest, z.Not(accepted)],
                published[dest] == expected, counterexample=True)


def episode_suffix():
    n, i, j, a, b = z.Ints("count step probe last other")
    live = z.Array("connected", z.IntSort(), z.BoolSort())
    domain = [0 <= i, i < n, z.Not(live[n - 1])]

    def owner(start, last):
        path = z.ForAll([j], z.Implies(z.And(start <= j, j < last), live[j]))
        return z.And(start <= last, last < n, z.Not(live[last]), path)

    yield check("last sample starts a suffix", domain, owner(n - 1, n - 1))
    yield check("every terminal starts its own suffix", domain + [z.Not(live[i])], owner(i, i))
    yield check("predecessor inherits the next owner", domain + [live[i], owner(i + 1, a)], owner(i, a))
    yield check("no two suffix workers reach the same element", domain + [owner(i, a), owner(i, b)], a == b)
    yield check("reverse step stays in bounds and decreases", domain + [i > 0], z.And(0 <= i - 1, i - 1 < i))

    gain, tail, delta = z.FPs("gain tail delta", z.Float32())
    args = [gain == z.FPVal(1 - 2**-13, z.Float32()), tail == z.FPVal(1 + 2**-13, z.Float32()),
            delta == z.FPVal(-1, z.Float32())]
    rounded = z.fpAdd(z.RNE(), z.fpMul(z.RNE(), gain, tail), delta)
    fused = z.fpFMA(z.RNE(), gain, tail, delta)
    yield check("fusing multiply and add preserves FP32 advantage", args, z.fpEQ(rounded, fused), counterexample=True)


def reset_and_scoring():
    start, end, offset = z.Ints("clip_start clip_end requested_offset")
    lo, hi = -(2**63), 2**63 - 1
    domain = [0 <= start, start < end, end <= hi, lo <= offset, offset <= hi]
    room = end - start - 2
    latest = z.If(room < 0, 0, room)
    step = z.If(offset < 0, 0, z.If(offset <= latest, offset, latest))
    frame = start + step
    yield check("reset reserves a transition even in a two-frame clip", domain, z.And(start <= frame, frame < end))
    yield check("reset preserves two transitions when possible", domain + [room >= 0], frame + 2 <= end)
    yield check("clamp before addition avoids signed overflow", domain,
                z.And(lo <= room, room <= hi, 0 <= step, step <= hi, frame <= hi))
    legacy = z.If(start + offset <= end - 2, start + offset, end - 2)
    yield check("ordinary reset offsets are unchanged", domain + [room >= 0, offset >= 0, start + offset <= hi],
                frame == legacy)
    yield check("old reset stays in two-frame clip", domain + [start == 1, end == 2, offset == 0],
                legacy >= start, counterexample=True)
    yield check("unbounded signed addition is representable", domain + [offset == hi, start > 0],
                start + offset <= hi, counterexample=True)

    # The count of true entries is additive across a cut at index k. If the
    # prefix has length k and contains k trues, the suffix cannot contain any.
    length, count, prefix, suffix, budget = z.Ints("length count prefix suffix budget")
    counts = [0 < count, count <= budget, count <= length, 0 <= prefix, prefix <= count,
              0 <= suffix, suffix <= length - count, prefix + suffix == count]
    yield check("alive prefix forbids a later restart", counts + [prefix == count], suffix == 0)
    yield check("every interrupted prefix leaves a live suffix", counts + [prefix < count], suffix > 0)
    yield check("count alone certifies completion", counts + [count == budget, length == 3, budget == 2],
                prefix == count, counterexample=True)
    yield check("clipped completion equals the exact fraction", counts,
                z.And(budget >= 1, 0 < z.ToReal(count) / budget, z.ToReal(count) / budget <= 1))
    yield check("complete clip uses exactly the budget", counts, (count >= budget) == (count == budget))
    zero = z.FPVal(0, z.Float32())
    yield check("a mean over no active joints is finite", [], z.Not(z.fpIsNaN(z.fpDiv(z.RNE(), zero, zero))),
                counterexample=True)


def joint_backward():
    # Model each update as a deterministic function of its own state (including
    # moments and parameters), and its own gradient. No commutation of floats.
    sort = z.IntSort()
    a, v, features, step = z.Ints("actor_slot value_slot detached_features next_actor_state")
    state = z.Array("optimizer_state", sort, sort)
    grad = z.Function("value_gradient", sort, sort, sort)
    update = z.Function("value_update", sort, sort, sort)
    old = z.Store(state, a, step)
    before = grad(state[v], features)
    after = grad(old[v], features)
    yield check("actor write preserves value gradient", [a != v], before == after)
    yield check("joint backward preserves both optimizer states", [a != v],
                z.Store(old, v, update(old[v], after)) == z.Store(old, v, update(old[v], before)))
    yield check("aliased actor and value slots are safe", [a == v, state[v] != step], before == after,
                counterexample=True)
    yield check("recomputing features after actor step is safe", [a != v, state[a] != step],
                grad(state[v], state[a]) == grad(old[v], old[a]), counterexample=True)


def optimized_paths():
    budget, width, i = z.Ints("remaining_before width lane")
    done = z.Bool("done")
    active = z.If(budget < width, budget, width)
    closing = z.And(i < active, z.Or(done, i >= budget - active))
    lanes = [width > 0, budget > 0, 0 <= i, i < width]
    yield check("skip budget mask before final two batches", lanes + [budget >= 2 * width], closing == done)
    yield check("budget cut never closes a live lane", lanes + [budget == width, z.Not(done)],
                z.Not(closing), counterexample=True)

    frame, end, t = z.Ints("frame clip_last rollout_offset")
    domain = [0 <= frame, frame <= end, 0 <= t]
    current = z.If(frame + t > end, end, frame + t)
    following = z.If(current + 1 > end, end, current + 1)
    yield check("lookup of frozen goal has the same clipped successor", domain,
                following == z.If(frame + t + 1 > end, end, frame + t + 1))
    yield check("unclipped frozen successor stays within clip", domain + [frame == end],
                current + 1 <= end, counterexample=True)

    def address(lane, k):
        return 4 * lane + 128 * (k / 4) + k % 4

    a, b, j, k = z.Ints("lane_a lane_b item_a item_b")
    valid = [0 <= a, a < 32, 0 <= j, j < 8]
    yield check("RMS aligned loads stay in one row", valid, z.And(0 <= address(a, j), address(a, j) < 256))
    other = [0 <= b, b < 32, 0 <= k, k < 8]
    yield check("RMS aligned loads address distinct columns", valid + other + [address(a, j) == address(b, k)],
                z.And(a == b, j == k))

    bf16 = z.FPSort(8, 8)
    x, y, w = z.FPs("large small negative", bf16)

    def add(left, right):
        return z.fpAdd(z.RNE(), left, right)

    terms = [x == z.FPVal(256, bf16), y == z.FPVal(1, bf16), w == z.FPVal(-256, bf16)]
    claim = add(add(x, y), w) == add(x, add(y, w))
    # Z3's pretty printer otherwise drops the parentheses on both sides.
    witness = check("BF16 sums can be reassociated", terms, claim, counterexample=True)
    yield dict(witness, claim=claim.sexpr())


def small_world():
    w, row, col, k, n = z.Ints("world row col tile_index active_rows")
    tile = [0 <= w, w < 2, 0 <= n, n <= 384, 0 <= k, k * 16 < n,
            0 <= row, row < 16, 0 <= col, col < 31]
    offset = ((384 * w + k * 16 + row) * 32 + col)
    yield check("last Jacobian tile stays in its world", tile,
                z.And(384 * 32 * w <= offset, offset < 384 * 32 * (w + 1)))
    yield check("padding lanes of last tile are all active", tile, k * 16 + row < n, counterexample=True)
    pivot = [1 <= k, k <= 30, 0 <= col, col < k]
    yield check("back solve reads a stored transpose entry", pivot, z.And(k < 31, col < 30, k * 33 + col < 1056))
    a, b = z.Ints("other_row other_col")
    upper = [0 <= row, row <= col, col < 31, 0 <= a, a <= b, b < 31]
    yield check("upper Hessian cells never alias", upper + [32 * row + col == 32 * a + b],
                z.And(row == a, col == b))

    # One decrement per newly converged world, independent of which atomic wins.
    live, live2, stop, stop2 = z.Bools("live0 live1 stop0 stop1")
    old = z.If(live, 1, 0) + z.If(live2, 1, 0)
    active = old - z.If(z.And(live, stop), 1, 0) - z.If(z.And(live2, stop2), 1, 0)
    pending = z.Or(z.And(live, z.Not(stop)), z.And(live2, z.Not(stop2)))
    yield check("Newton loop exits exactly when neither world is pending", [],
                z.And(active >= 0, (active > 0) == pending))

    fp = z.Float32()
    x, y, c = z.FPs("left right base", fp)
    args = [x == z.FPVal(1 + 2**-23, fp), y == z.FPVal(1 - 2**-23, fp), c == z.FPVal(-1, fp)]
    separate = z.fpAdd(z.RNE(), z.fpMul(z.RNE(), x, y), c)
    yield check("incremental Hessian products can always use fused add", args,
                separate == z.fpFMA(z.RNE(), x, y, c), counterexample=True)
    args = [x == z.FPVal(2**24, fp), y == z.FPVal(1, fp), c == z.FPVal(-(2**24), fp)]
    claim = z.fpAdd(z.RNE(), z.fpAdd(z.RNE(), x, y), c) == z.fpAdd(z.RNE(), z.fpAdd(z.RNE(), x, c), y)
    result = check("row append order cannot change FP32 sums", args, claim, counterexample=True)
    yield dict(result, claim=claim.sexpr())


def finite_checks():
    # Saturate Boolean reachability, including the residual connection. Every
    # longer path in this seven-node graph contains a removable cycle.
    reach = [{i} | {j for j, allowed in enumerate(row) if allowed} for i, row in enumerate(BLOCK_MASK_7X7)]
    for k in range(len(reach)):
        reach = [deps | reach[k] if k in deps else deps for deps in reach]
    assert reach[0] == {0} and reach[5] == {0, 2, 4, 5} and reach[6] == {0, 1, 2, 3, 6}
    # Each selected quaternion candidate owns all three off-diagonal pairs once.
    for k in range(4):
        assert sorted((k ^ j) - 1 for j in range(4) if j != k) == [0, 1, 2]
    assert all(set.union(*(reach[k] for k in deps)) == deps for deps in reach)
    assert tuple(i - 49 for i in HISTORY_OLD_INDICES) == HISTORY_OLD_OFFSETS
    assert tuple(i - 49 for i in HISTORY_RECENT_INDICES) == HISTORY_RECENT_OFFSETS
    cfg = WAVConfig()
    assert 23 * NUM_SLOTS + 9 == cfg.kappa_dim == 722
    assert 14 * (3 + 6) + NUM_SLOTS + 1 == cfg.ref_frame_dim == 158
    assert cfg.hist_token_dim == cfg.obs_dim + NUM_SLOTS == 99
    for delay in range(13):
        for sub in range(4):
            age = command_age(delay, sub, 4)
            assert 0 <= age <= 3 and -4 * age <= sub - delay < -4 * age + 4
    return dict(
        mask_closure=[sorted(row) for row in reach],
        role_transitions=role_transitions(),
        delay_substep_combinations=52,
        old_offsets=HISTORY_OLD_OFFSETS,
        recent_offsets=HISTORY_RECENT_OFFSETS,
        kappa=cfg.kappa_dim,
        reference=cfg.ref_frame_dim,
        history=cfg.hist_token_dim,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = (indexing, budgets, algebra, storage_and_evaluation, consensus, geometry, trajectory, numerical,
              schedules, initialization, training_adjoint, partial_results, episode_suffix, reset_and_scoring,
              joint_backward, optimized_paths, small_world)
    checks = [dict(item, group=group.__name__) for group in groups for item in group()]
    assert len({x["name"] for x in checks}) == len(checks)
    report = {"z3_version": z.get_version_string(), "finite": finite_checks(), "obligations": checks}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Proofs",
        sum(x["negation"] == "unsat" for x in checks),
        "counterexamples",
        sum(x["negation"] == "sat" for x in checks),
    )


if __name__ == "__main__":
    main()
