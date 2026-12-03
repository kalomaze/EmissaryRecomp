#!/usr/bin/env python3
"""Hot-function link order for the game binary (projects/brawl/symbol_order.txt), from a cycle profile.

    gen_symbol_order.py order --binary WiiCompiled --samples run/ips.json.gz [...] [--mode c3|hot|addr]
                              [--coverage 0.995] [-o projects/brawl/symbol_order.txt]
    gen_symbol_order.py stats --binary WiiCompiled --samples run/ips.json.gz [...] --linked OTHER [--order FILE]

Input: per-ip samples of the game thread ({"ips": {"<hex ip>": [cycles, instructions, ibs], ...}}, gzipped JSON, as
written by the rollback-bench perf profiler) taken on --binary, an unstripped build of the same tree. Each ip is
attributed to the function symbol holding it (nm); only the binary's executable segment counts.

The hot set is the smallest set of symbols holding --coverage of the sampled cycles, translated (func_X, func_X_body,
func_X_pp) and runtime alike. A translated wrapper and its body always go together, wrapper first (the guard falls
or jumps into the body), whichever of the two is hot. Orders (--mode):
  addr  the hot set in its current address order: compaction alone
  hot   descending cycles
  c3    call-chain clustering (Ottoni & Maher, "Optimizing function placement for large-scale data-center
        applications", CGO 2017; the same algorithm as lld's --call-graph-profile-sort): a static call graph of the
        hot set from the binary's direct call/jmp instructions (objdump), each edge weighted by the callee's cycles
        split evenly over its hot callers; clusters capped at 1 MiB, then ordered by density (cycles per byte).

The output is one symbol per line ('#' comments). The link (runtime/cmake/Layout.cmake, MKW_SYMBOL_ORDER_FILE) puts
those functions first in .text in that order; symbols a later build no longer has are ignored, so a stale file only
costs locality, never correctness. Names are stable across rebuilds (func_<guest address>[_pp][_body] and mangled
runtime names).

stats: where the profiled cycles land in --linked (a relink of the same code in another order: each sampled ip is
moved with its function by symbol name): the hot set's address span, and how many distinct 4 KiB / 64 KiB / 2 MiB
pages hold 50/80/95/99.5% of the cycles.
"""
import argparse
import bisect
import collections
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

WRAPPER = re.compile(r'^(func_[0-9A-F]{8}(?:_pp)?)(_body)?$')
MAX_CLUSTER = 1 << 20      # lld's C3 cluster cap
MAX_DEGRADATION = 8        # lld: do not merge into a cluster whose density would fall below 1/8


def text_range(exe):
    out = subprocess.run(['readelf', '-lW', str(exe)], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        p = line.split()
        if p and p[0] == 'LOAD' and p[6:-1] == ['R', 'E']:
            return int(p[2], 16), int(p[2], 16) + int(p[5], 16)
    raise SystemExit(f'{exe}: no read-execute LOAD segment')


def symbols(exe):
    """[(start, size, name)] of the sized function symbols in the executable segment, by address (one name per
    address: the largest); name counts; and {name: [other names at its address]} (C1/C2 constructor aliases etc.)."""
    lo, hi = text_range(exe)
    out = subprocess.run(['nm', '-n', '-S', '--defined-only', str(exe)], capture_output=True, text=True, check=True).stdout
    ents, count, names = {}, collections.Counter(), collections.defaultdict(list)
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in 'tTwW':
            a, n = int(p[0], 16), int(p[1], 16)
            if lo <= a < hi and n:
                count[p[3]] += 1
                names[a].append(p[3])
                if a not in ents or n > ents[a][1]:
                    ents[a] = (a, n, p[3])
    aliases = {e[2]: [n for n in names[a] if n != e[2]] for a, e in ents.items()}
    return sorted(ents.values()), count, aliases


def load_samples(paths, exe):
    """{symbol: {offset: cycles}} and the total cycles in the executable segment (with those outside any symbol)."""
    syms, _, _ = symbols(exe)
    starts = [s[0] for s in syms]
    lo, hi = text_range(exe)
    per = collections.defaultdict(collections.Counter)
    total = 0
    for path in paths:
        with gzip.open(path, 'rt') as f:
            ips = json.load(f)['ips']
        for k, v in ips.items():
            ip = int(k, 16)
            if not lo <= ip < hi or not v[0]:
                continue
            total += v[0]
            i = bisect.bisect_right(starts, ip) - 1
            if i >= 0 and ip < syms[i][0] + syms[i][1]:
                per[syms[i][2]][ip - syms[i][0]] += v[0]
    return per, total, syms


def hot_set(per, total, coverage):
    cyc = {s: sum(o.values()) for s, o in per.items()}
    hot, acc = [], 0
    for s in sorted(cyc, key=lambda s: (-cyc[s], s)):
        if acc >= coverage * total:
            break
        hot.append(s)
        acc += cyc[s]
    return hot, cyc


def units(hot, syms, cyc):
    """Placement units: a translated wrapper with its body (wrapper first), or a lone symbol. {key: [names]}."""
    have = {s[2] for s in syms}
    out = {}
    for s in hot:
        m = WRAPPER.match(s)
        key = m.group(1) if m else s
        if key in out:
            continue
        if m:
            out[key] = [n for n in (key, key + '_body') if n in have]
        else:
            out[key] = [s]
    return out


def call_graph(exe, names):
    """{(caller, callee)} for direct call/jmp/jcc instructions between distinct symbols; names: {any name: canonical}."""
    edges = set()
    cur = None
    head = re.compile(r'^[0-9a-f]+ <(.+)>:$')
    insn = re.compile(r'^\s*[0-9a-f]+:\s+(call|jmp|j[a-z]+)\s+[0-9a-f]+ <([^>+]+)>$')
    proc = subprocess.Popen(['objdump', '-d', '--no-show-raw-insn', '-j', '.text', str(exe)], stdout=subprocess.PIPE,
                            text=True, bufsize=1 << 20)
    for line in proc.stdout:
        if line.endswith('>:\n'):
            m = head.match(line.rstrip('\n'))
            cur = names.get(m.group(1)) if m else None
            continue
        if cur is None or ('call' not in line and '\tj' not in line):
            continue
        m = insn.match(line.rstrip('\n'))
        callee = names.get(m.group(2)) if m else None
        if callee and callee != cur:
            edges.add((cur, callee))
    if proc.wait():
        raise SystemExit('objdump failed')
    return edges


def c3(order_keys, unit_of, ucyc, usize, edges):
    """Call-chain clustering over units; returns the units in placement order."""
    callers = collections.defaultdict(set)
    for a, b in edges:
        ua, ub = unit_of[a], unit_of[b]
        if ua != ub:
            callers[ub].add(ua)
    weight = {}
    for ub, cs in callers.items():
        for ua in cs:
            weight[(ua, ub)] = ucyc[ub] / len(cs)
    cluster = {u: [u] for u in order_keys}
    of = {u: u for u in order_keys}
    csize = dict(usize)
    ccyc = dict(ucyc)
    for u in sorted(order_keys, key=lambda u: (-ucyc[u], u)):
        if not callers[u]:
            continue
        p = max(callers[u], key=lambda c: (weight[(c, u)], c))
        cp, cu = of[p], of[u]
        if cp == cu or csize[cp] + csize[cu] > MAX_CLUSTER:
            continue
        dp = ccyc[cp] / max(csize[cp], 1)
        dn = (ccyc[cp] + ccyc[cu]) / max(csize[cp] + csize[cu], 1)
        if dn * MAX_DEGRADATION < dp:
            continue
        cluster[cp].extend(cluster[cu])
        for v in cluster[cu]:
            of[v] = cp
        csize[cp] += csize.pop(cu)
        ccyc[cp] += ccyc.pop(cu)
        del cluster[cu]
    heads = sorted(cluster, key=lambda c: (-ccyc[c] / max(csize[c], 1), c))
    return [u for c in heads for u in cluster[c]]


def cmd_order(args):
    per, total, syms = load_samples(args.samples, args.binary)
    hot, cyc = hot_set(per, total, args.coverage)
    addr = {s[2]: s[0] for s in syms}
    size = {s[2]: s[1] for s in syms}
    us = units(hot, syms, cyc)
    unit_of = {n: k for k, ns in us.items() for n in ns}
    ucyc = {k: sum(cyc.get(n, 0) for n in ns) for k, ns in us.items()}
    usize = {k: sum(size[n] for n in ns) for k, ns in us.items()}
    keys = list(us)
    _, count, aliases = symbols(args.binary)
    if args.mode == 'addr':
        keys.sort(key=lambda k: addr[us[k][0]])
        how = 'kept in their address order in the profiled binary'
    elif args.mode == 'hot':
        keys.sort(key=lambda k: (-ucyc[k], k))
        how = 'by descending cycles'
    else:
        edges = call_graph(args.binary, {a: n for n in unit_of for a in [n] + aliases.get(n, [])})
        keys = c3(keys, unit_of, ucyc, usize, edges)
        how = (f'clustered by call affinity (C3, {len(edges)} static direct-call edges, each weighted by the callee\'s '
               'cycles over its hot callers; 1 MiB clusters by density)')
    # Every name of each function: the linker matches sections by the name they were emitted under (a constructor's
    # section is named after one of its aliases, which may not be the one nm lists first).
    names = [a for k in keys for n in us[k] for a in [n] + aliases.get(n, [])]
    dup = [n for n in names if count[n] > 1]
    covered = sum(cyc.get(n, 0) for n in names)
    lines = [
        '# Hot functions of the game binary, placed first in .text in this order (runtime/cmake/Layout.cmake,',
        '# MKW_SYMBOL_ORDER_FILE). Symbols a build does not have are ignored. Regenerate with',
        f'# projects/brawl/tools/gen_symbol_order.py order --mode {args.mode} --coverage {args.coverage}',
        f'# from a cycle profile of the game thread ({len(args.samples)} runs of one Project+ replay, rollback distance 4).',
        f'# {len(names)} symbols ({sum(size.get(n, 0) for n in names)} bytes) holding {covered / total:.2%} of the sampled cycles '
        f'in the binary\'s text,',
        f'# {how}.',
    ]
    text = '\n'.join(lines + names) + '\n'
    Path(args.output).write_text(text)
    print(f'{args.output}: {len(names)} symbols, {len(us)} units, {sum(size.get(n, 0) for n in names)} bytes, '
          f'{covered / total:.2%} of {total} samples; {len(dup)} names defined more than once', file=sys.stderr)


def page_stats(per, total, syms_new):
    where = {s[2]: s[0] for s in syms_new}
    lost = 0
    pts = []
    for s, offs in per.items():
        if s not in where:
            lost += sum(offs.values())
            continue
        a = where[s]
        pts.extend((a + o, c) for o, c in offs.items())
    res = {'lost_cycles': lost}
    for shift, label in ((12, '4K'), (16, '64K'), (21, '2M')):
        pages = collections.Counter()
        for ip, c in pts:
            pages[ip >> shift] += c
        row, acc, n, marks = {}, 0, 0, [0.5, 0.8, 0.95, 0.995]
        mi = 0
        for p, c in pages.most_common():
            acc += c
            n += 1
            while mi < len(marks) and acc >= marks[mi] * total:
                row[marks[mi]] = n
                mi += 1
        for m in marks[mi:]:
            row[m] = None
        res[label] = row
    return res


def cmd_stats(args):
    per, total, syms = load_samples(args.samples, args.binary)
    hot, cyc = hot_set(per, total, args.coverage)
    names = [n for ns in units(hot, syms, cyc).values() for n in ns]
    for exe in [args.binary] + args.linked:
        new, _, al = symbols(exe)
        new = new + [(a, n, x) for a, n, s in new for x in al[s]]
        size = {s[2]: s[1] for s in new}
        res = page_stats(per, total, new)
        where = {s[2]: s[0] for s in new}
        present = [n for n in names if n in where]
        lo = min(where[n] for n in present)
        hi = max(where[n] + size[n] for n in present)
        hb = sum(size[n] for n in present)
        print(f'{exe}: hot set {len(present)}/{len(names)} symbols, {hb} bytes, span {hi - lo} bytes '
              f'[{lo:#x}, {hi:#x}), cycles not found {res["lost_cycles"]}')
        for label in ('4K', '64K', '2M'):
            r = res[label]
            print(f'  {label:>3} pages for 50/80/95/99.5%: ' + ' / '.join(str(r[m]) for m in (0.5, 0.8, 0.95, 0.995)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('order', 'stats'):
        p = sub.add_parser(name)
        p.add_argument('--binary', type=Path, required=True, help='the profiled binary (unstripped)')
        p.add_argument('--samples', type=Path, nargs='+', required=True, help='ips.json.gz files of runs on --binary')
        p.add_argument('--coverage', type=float, default=0.995)
        if name == 'order':
            p.add_argument('--mode', choices=('c3', 'hot', 'addr'), default='c3')
            p.add_argument('-o', '--output', default='projects/brawl/symbol_order.txt')
        else:
            p.add_argument('--linked', type=Path, nargs='*', default=[], help='relinked binaries to compare')
    args = ap.parse_args()
    (cmd_order if args.cmd == 'order' else cmd_stats)(args)


if __name__ == '__main__':
    main()
