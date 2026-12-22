"""Exact fixed batches for independent categorical buckets; Python integers as bitsets.
A is a list of lists of nonnegative left counts. A query asks if a position is the chosen one.
pin=None permits all probes. A pinned index (e.g., no match) must be left untested.
"""


def add(P, vals, mask):
    q = 0
    for v in vals:
        q |= P << v
    return q & mask


def plan(A, t, pin=None, price=None):
    lo = [min(a) for a in A]
    t -= sum(lo)
    V = [sorted({x - minimum for x in a}) for a, minimum in zip(A, lo)]
    if t < 0 or t >= sum(v[-1] for v in V):
        return [() for a in A]
    V = [[x for x in v if x <= t] for v in V]
    mask = (1 << (t + 1)) - 1
    P = [1]
    for v in V:
        P.append(add(P[-1], v, mask))
    R = 1
    out = []
    for b in reversed(range(len(A))):
        a = A[b]
        base = lo[b]
        # convolution of prefix and suffix supports truncated to t
        p = P[b]
        other = 0
        # dense interval fast path
        if not (p & (p + 1) or R & (R + 1)):
            other = (1 << min(t + 1, p.bit_length() + R.bit_length() - 1)) - 1
        else:
            while p:
                low = p & -p
                other |= R << (low.bit_length() - 1)
                p -= low
            other &= mask
        Q = sorted(set(a))
        c = {Q[0]: 0}
        j = 0
        for x, y in zip(Q, Q[1:]):
            h = t - (x - base)
            lower = max(0, t - (y - base) + 1)
            if h >= lower and ((other >> lower) & ((1 << (h - lower + 1)) - 1)):
                j += 1
            c[y] = j
        wt = [0] * (j + 1)
        for i, x in enumerate(a):
            wt[c[x]] += price[b][i] if price is not None else 1
        k = c[a[pin[b]]] if pin is not None and pin[b] is not None else wt.index(max(wt))
        out.append(tuple(i for i, x in enumerate(a) if c[x] != k))
        R = add(R, V[b], mask)
    return out[::-1]


def scan(A, t, pin=None, price=None):
    """Sorted-support version using two pointers per boundary."""
    lo = [min(a) for a in A]
    t -= sum(lo)
    if t < 0 or t >= sum(max(a) - minimum for a, minimum in zip(A, lo)):
        return [() for a in A]
    V = [sorted(set(x - minimum for x in a)) for a, minimum in zip(A, lo)]

    def extend(P, vals):
        H = bytearray(t + 1)
        for v in vals:
            for x in P:
                if x + v > t:
                    break
                H[x + v] = 1
        return [i for i, v in enumerate(H) if v]

    prefix = [[0]]
    for v in V:
        prefix.append(extend(prefix[-1], v))
    tail = [0]
    result = []
    for i in reversed(range(len(A))):

        def crosses(x, y):
            j = len(tail) - 1
            for p in prefix[i]:
                while j >= 0 and p + tail[j] > t - x:
                    j -= 1
                if j < 0:
                    return False
                if p + tail[j] > t - y:
                    return True
            return False

        C = {0: 0}
        for x, y in zip(V[i], V[i][1:]):
            C[y] = C[x] + int(crosses(x, y))
        cls = [C[x - lo[i]] for x in A[i]]
        weights = [0] * (1 + max(cls))
        for j, c in enumerate(cls):
            weights[c] += price[i][j] if price is not None else 1
        keep = (
            cls[pin[i]] if pin is not None and pin[i] is not None else weights.index(max(weights))
        )
        result.append(tuple(j for j, c in enumerate(cls) if c != keep))
        tail = extend(tail, V[i])
    return result[::-1]
