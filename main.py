"""Exact minimum set cover, least CPU.

For each instance (universe U <= 40, subsets M <= 64) print the size of a
smallest cover, or -1 when some element is in no subset.

Method, per instance:
  * subsets as Python-int bitmasks; duplicates and dominated subsets
    (a subset of another subset) are dropped;
  * a fractional-packing lower bound: element weights w >= 0 with every
    subset's weight sum <= 1, built by scaling a degree/size heuristic to
    feasibility and then one coordinate-ascent pass (each element raised
    until some subset containing it is tight).  Any cover needs at least
    ceil(sum w) subsets;
  * a greedy cover as the upper bound;
  * iterative-deepening DFS deciding "cover with k subsets?" for
    k = lower bound, lower bound + 1, ...  It branches on a minimum-degree
    uncovered element, trying its subsets in decreasing gain order, with
    exclusion branching (later branches exclude earlier candidates, so a
    combination is never revisited in another order) and a transposition
    table of failed (uncovered, excluded) states;
  * node pruning by four bounds: remaining weight, uncovered count over
    the largest subset, the sum of the k largest subset gains (gains for
    all subsets at once via packed byte fields in one big integer), and a
    greedy packing of pairwise-incompatible elements.

Reads /input/<id>.in (MAKEFUN_INPUT_DIR overrides the directory) and
writes /output/<id>.out (MAKEFUN_OUTPUT_DIR overrides), as the grader
hands cases over; with no input file it falls back to stdin/stdout.
"""

import math
import os
import sys

BIT = [1 << i for i in range(64)]
FIELD = [255 << (8 * i) for i in range(64)]
# TGE[t] translates a gains byte to 1 when it is >= t, else 0.
TGE = [b"\x00" * t + b"\x01" * (256 - t) for t in range(41)]


def solve(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks = list({m for m in masks if m})
    if full in masks:
        return 1
    # Drop dominated subsets: sorted by size, a subset contained in an
    # already-kept (larger or equal) subset can never help a minimum cover.
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        for kk in keep:
            if m & ~kk == 0:
                break
        else:
            keep.append(m)
    masks = keep
    M = len(masks)

    sets = []
    elem = [[] for _ in range(U)]      # elem[e] = subset indices holding e
    deg = [0] * U
    maxsz = [0] * U                    # largest subset size holding e
    for i, m in enumerate(masks):
        s = []
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            s.append(e)
            mm ^= b
            elem[e].append(i)
            deg[e] += 1
        sets.append(s)
        ls = len(s)
        for e in s:
            if ls > maxsz[e]:
                maxsz[e] = ls

    # Fractional-packing weights: heuristic start, scaled feasible, then
    # coordinate ascent.  sums[i] stays the weight of subset i.
    w = [1.0 / (maxsz[e] * math.sqrt(deg[e])) if deg[e] else 0.0
         for e in range(U)]
    mx = max(sum(map(w.__getitem__, s)) for s in sets)
    w = [x / mx for x in w]
    sums = [sum(map(w.__getitem__, s)) for s in sets]
    for e in range(U):
        if not elem[e]:
            continue
        slack = 1.0 - max(map(sums.__getitem__, elem[e]))
        if slack > 1e-12:
            w[e] += slack
            for i in elem[e]:
                sums[i] += slack
    wsum = sum(w)
    sw = sums
    maxsize = max(m.bit_count() for m in masks)

    # conflict[e] = elements sharing a subset with e (packing bound), and
    # a packing order by increasing conflict size.
    conflict = [0] * U
    for e in range(U):
        c = 0
        for i in elem[e]:
            c |= masks[i]
        conflict[e] = c
    porder = sorted(range(U), key=lambda e: conflict[e].bit_count())

    # Threshold masks for minimum-degree branching: thr[t] holds the
    # elements whose degree is at most the t-th distinct degree value, so
    # the first threshold meeting the uncovered set gives a min-degree
    # element with a few big-int ANDs instead of a scan.
    thr = []
    for t in sorted(set(deg)):
        m = 0
        for e in range(U):
            if deg[e] <= t:
                m |= 1 << e
        thr.append(m)

    # Packed gains: E[e] has a 1 in byte i for each subset i holding e, so
    # summing E[e] over uncovered e gives every subset's gain in its own
    # byte field of one integer.  P[j][v] pre-sums E over the bits of byte
    # j of the uncovered mask, making all gains five table lookups.
    POW = [1 << (8 * i) for i in range(M)]
    E = [sum(map(POW.__getitem__, elem[e])) for e in range(U)]
    nbytes = (U + 7) // 8
    P = []
    for j in range(nbytes):
        tab = [0]
        for b in range(8):
            e = 8 * j + b
            eb = E[e] if e < U else 0
            tab += [x + eb for x in tab]
        P.append(tab)

    # Greedy cover: the upper bound the search has to beat or match.
    rem = full
    ub = 0
    while rem:
        gains = [(m & rem).bit_count() for m in masks]
        rem &= ~masks[gains.index(max(gains))]
        ub += 1

    def packing(rem, limit):
        # Greedy maximal set of elements no two of which share a subset;
        # each subset covers at most one of them, so its size bounds any
        # cover of rem from below.  Stops as soon as it passes limit.
        c = 0
        for e in porder:
            if rem >> e & 1:
                c += 1
                if c > limit:
                    return c
                rem &= ~conflict[e]
                if not rem:
                    break
        return c

    lb = max(math.ceil(wsum - 1e-9), -(-U // maxsize), packing(full, 99))
    if lb >= ub:
        return ub

    failed = {}

    def dfs(rem, k, ws, excluded=0, excl_fields=0):
        # Decide whether rem can be covered with k allowed subsets.
        # ws is a lower bound on the weight of rem (root weight minus the
        # weights of subsets already taken), so ws > k prunes.
        if not rem:
            return True
        if ws > k + 1e-9:
            return False
        pc = rem.bit_count()
        if pc > k * maxsize:
            return False
        if k == 1:
            e = (rem & -rem).bit_length() - 1
            for i in elem[e]:
                if not (excluded >> i) & 1 and masks[i] & rem == rem:
                    return True
            return False
        key = (rem, excluded)
        if failed.get(key, -1) >= k:
            return False
        # Gain bound: the k largest gains of allowed subsets must reach pc.
        if nbytes == 5:
            packed = (P[0][rem & 255] + P[1][(rem >> 8) & 255]
                      + P[2][(rem >> 16) & 255] + P[3][(rem >> 24) & 255]
                      + P[4][rem >> 32])
        else:
            packed = 0
            j = 0
            r = rem
            while r:
                v = r & 255
                if v:
                    packed += P[j][v]
                r >>= 8
                j += 1
        gains = ((packed & ~excl_fields).to_bytes(M, "little")
                 if excl_fields else packed.to_bytes(M, "little"))
        # Quick pass: k gains of at least ceil(pc/k) already reach pc.
        if sum(gains.translate(TGE[-(-pc // k)])) < k:
            s = 0
            need = k
            for v in range(max(gains), 0, -1):
                c = gains.count(v)
                if c >= need:
                    s += v * need
                    break
                s += v * c
                need -= c
                if s >= pc:
                    break
            if s < pc:
                failed[key] = k
                return False
        if packing(rem, k) > k:
            failed[key] = k
            return False
        # Branch on a minimum-degree uncovered element.
        best_e = 0
        for tm in thr:
            mm = rem & tm
            if mm:
                best_e = (mm & -mm).bit_length() - 1
                break
        cands = [i for i in elem[best_e] if not (excluded >> i) & 1]
        if not cands:
            failed[key] = k
            return False
        ordered = sorted(cands, key=gains.__getitem__, reverse=True)
        # Exclusion branching: branch i takes candidate i and excludes
        # every earlier candidate, partitioning covers by the first
        # candidate (in this order) that they use.
        excl_before = excluded
        fields_before = excl_fields
        for i in ordered:
            if dfs(rem & ~masks[i], k - 1, ws - sw[i],
                   excl_before | BIT[i], fields_before | FIELD[i]):
                return True
            excl_before |= BIT[i]
            fields_before |= FIELD[i]
        if failed.get(key, -1) < k:
            failed[key] = k
        return False

    for k in range(lb, ub):
        if dfs(full, k, wsum):
            return k
    return ub


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    i = 1
    out = []
    bg = BIT.__getitem__
    for _ in range(nums[0]):
        U = nums[i]
        M = nums[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = nums[i]
            i += 1
            # Elements of a subset are distinct, so summing their bits
            # builds the mask.
            masks.append(sum(map(bg, nums[i:i + k])))
            i += k
        out.append(str(solve(U, masks)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        sys.stdout.write(run(sys.stdin.buffer.read()))
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(run(data))


if __name__ == "__main__":
    main()
