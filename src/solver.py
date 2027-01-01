"""Independent backtracking solver for checking puzzle uniqueness."""


def solve(q):
    a = [int(c) if c != "." else 0 for c in q]
    used = [0] * 27
    units = [(i // 9, 9 + i % 9, 18 + i // 27 * 3 + i % 9 // 3) for i in range(81)]
    for i, v in enumerate(a):
        if v:
            for u in units[i]:
                assert not used[u] & (1 << v)
                used[u] |= 1 << v
    ans = []

    def recurse():
        size = 10
        for i, v in enumerate(a):
            if v:
                continue
            x, y, z = units[i]
            m = 1022 & ~(used[x] | used[y] | used[z])
            if not m:
                return
            if m.bit_count() < size:
                best, mask, size = i, m, m.bit_count()
                if size == 1:
                    break
        if size == 10:
            ans.append("".join(map(str, a)))
            return
        while mask and len(ans) < 2:
            b = mask & -mask
            mask -= b
            a[best] = b.bit_length() - 1
            for u in units[best]:
                used[u] |= b
            recurse()
            for u in units[best]:
                used[u] ^= b
            a[best] = 0

    recurse()
    assert len(ans) == 1
    return ans[0]
