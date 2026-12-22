#!/usr/bin/env python
"""Regression test for read_ha.READ_HA.

Three layers:

1. SPEC CHECK -- an independent, vectorised re-implementation of the documented
   rules (see SPEC below) recomputes boundaries, winlen, t_events, jmin and
   pulses straight from the raw file and compares bit-exact against READ_HA's
   output. This validates the module under test against the intended physics,
   not just against itself.

2. EDGE / MD5 SUITE -- degenerate inputs (empty file, file without valid pulse
   headers) and md5 sidecar handling (correct / wrong digest / corrupted data /
   missing sidecar).

3. GOLDEN FINGERPRINT -- a compact per-file signature (jmin run-length
   encoding, counts, md5 hashes) compared against test_read_ha_golden.json.
   On failure it prints which fields and which jmin runs changed, so a
   behavioural change is located immediately.

Intended workflow when changing read_ha.py:
    python test_read_ha.py                     # all layers must pass
    python test_read_ha.py --read-ha OTHER.py  # test any other version
    python test_read_ha.py --regen             # refresh golden AFTER an
                                               # intended behaviour change
                                               # (spec layer must pass)

SPEC (read_ha rules, mirrored here independently):
  boundaries: index i with data[i] < 3, data[i+2] < 3,
              data[i+1] + 1 == data[i+3] (mod 2**16, uint16 counter wrap)
  header    : 4 words; winlen = diff(append(boundaries, n_words)) - 4
  kept      : winlen even and winlen > min_winlen
  tdiff     : data[b+3] + data[b]*32768 (uint32); t_events = 1e-8 * int64 cumsum
  decode    : v = raw - 32768; if v > 8192: v -= 16384; sample = -v
  jmin      : N_j = L//2 - j; s_j = interleave(O[j:], E) (O = odd, E = even raw
              offsets); tension_j = sum(diff(s_j)**2) / (2*N_j - 1);
              jmin = first j with strictly minimal tension, considering only
              tensions < 1e8; jmin = -1 if none qualifies (N_j <= 0 counts as
              no qualification)
  pulse row : for m < L//2 - jmin: row[2m] = s[jmin][2m] (odd stream),
              row[2m+1] = s[jmin][2m+1] (even stream); zero padded to width
              max_winlen. jmin > 0 marks faulty ADC synchronisation.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
MIN_WINLEN = 7      # mirrors dpsd_run: max(Baseline start, Baseline end)
MAX_WINLEN = 50     # mirrors dpsd_run: '#samples for analysis'
JMIN_THRESHOLD = 1e8


# ------------------------------------------------------------------ helpers
def decode_words(raw):
    # SPEC decode, vectorised
    v = raw.astype(np.int32) - 32768
    v = np.where(v > 8192, v - 16384, v)
    return -v


def spec_boundaries(raw):
    n = raw.shape[0]
    if n < 8:
        return np.empty(0, dtype=np.int64)
    lhs = (raw[1:n-2].astype(np.int64) + 1) & 0xFFFF   # counter wrap, explicit
    rhs = raw[3:n].astype(np.int64)
    cand = np.flatnonzero(lhs == rhs)
    ok = (raw[cand] < 3) & (raw[cand + 2] < 3)
    return cand[ok]


def spec_windows(raw, bnd):
    sb = np.append(bnd, raw.shape[0])
    wl = np.diff(sb) - 4
    iok = np.flatnonzero((wl % 2 == 0) & (wl > MIN_WINLEN))
    return bnd[iok] + 4, wl[iok], iok


def spec_t_events(raw, bnd, iok):
    tdiff = raw[bnd + 3].astype(np.uint32) + raw[bnd].astype(np.uint32) * 32768
    return (1e-8 * np.cumsum(tdiff, dtype=np.int64))[iok]


def spec_jmin_pulses(raw, ws, pl, max_winlen):
    n = raw.shape[0]
    M = int(pl.max())
    MN = M // 2
    G = decode_words(raw[np.clip(ws[:, None] + np.arange(M)[None, :], 0, n - 1)])
    E, O = G[:, 0::2], G[:, 1::2]
    M2 = E.shape[1]
    N0 = pl // 2
    T = np.full((ws.shape[0], 3), np.inf)
    for j in range(3):
        N = N0 - j
        Os = np.zeros_like(O)
        Os[:, :M2 - j] = O[:, j:]
        A = (E - Os).astype(np.int64)
        TA = np.where(np.arange(M2)[None, :] < N[:, None], A * A, 0).sum(axis=1)
        B = (E[:, :-1] - Os[:, 1:]).astype(np.int64)
        TB = np.where(np.arange(M2 - 1)[None, :] < (N - 1)[:, None], B * B, 0).sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            T[:, j] = np.where(N > 0, (TA + TB) / (2 * N - 1), np.inf)
    below = T < JMIN_THRESHOLD
    jmin = np.argmin(np.where(below, T, np.inf), axis=1)
    jmin[~below.any(axis=1)] = -1

    n2 = np.arange(MN)
    valid = (jmin >= 0)[:, None] & (n2[None, :] < (N0 - jmin)[:, None])
    pe = np.clip(ws[:, None] + 1 + 2 * jmin[:, None] + 2 * n2[None, :], 0, n - 1)
    po = np.clip(ws[:, None] + 2 * n2[None, :], 0, n - 1)
    pulses = np.zeros((ws.shape[0], max_winlen), dtype=np.int32)
    pulses[:, 0::2][:, :MN] = np.where(valid, decode_words(raw[pe]), 0)
    pulses[:, 1::2][:, :MN] = np.where(valid, decode_words(raw[po]), 0)
    return jmin, pulses


def rle(arr):
    out, prev = [], None
    for v in arr:
        v = int(v)
        if v == prev:
            out[-1][1] += 1
        else:
            out.append([v, 1])
            prev = v
    return out


def rle_expand(r):
    out = np.empty(sum(c for _, c in r), dtype=np.int64)
    k = 0
    for v, c in r:
        out[k:k + c] = v
        k += c
    return out


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


# ------------------------------------------------------------- spec layer
def spec_layer(mod, fin):
    raw = np.fromfile(fin, dtype=np.uint16)
    ha = mod.READ_HA(fin, check_md5=False, min_winlen=MIN_WINLEN, max_winlen=MAX_WINLEN)
    problems = []
    bnd = spec_boundaries(raw)
    if bnd.shape[0] == 0:
        if ha.status:
            problems.append('degenerate file (no valid headers): expected status=False, got True')
        return raw, problems, None
    ws, wl, iok = spec_windows(raw, bnd)
    jmin, pulses = spec_jmin_pulses(raw, ws, np.minimum(wl, MAX_WINLEN), MAX_WINLEN)
    t_ev = spec_t_events(raw, bnd, iok)

    if not np.array_equal(bnd, ha.boundaries[:-1]):
        problems.append('boundaries differ: spec %d, actual %d' % (bnd.shape[0], ha.boundaries.shape[0] - 1))
    if not np.array_equal(wl, ha.winlen):
        problems.append('winlen differs')
    if not np.array_equal(t_ev, ha.t_events):
        dt = np.abs(t_ev - ha.t_events)
        problems.append('t_events differ: max |diff| %.3e s (spec expects exact int64 cumsum)'
                        % (dt.max() if dt.size else -1))
    if not np.array_equal(pulses, ha.pulses):
        drows = np.flatnonzero((pulses != ha.pulses).any(axis=1))
        msg = 'pulses differ in %d of %d rows' % (drows.size, pulses.shape[0])
        if drows.size:
            i = int(drows[0])
            msg += ', first at window %d (spec jmin=%d): spec[:8] %s | actual[:8] %s' % (
                i, jmin[i], pulses[i][:8].tolist(), ha.pulses[i][:8].tolist())
        problems.append(msg)
    return raw, problems, (jmin, pulses, ha)


# --------------------------------------------------------- edge / md5 suite
def edge_md5_suite(mod, real_file):
    results = []  # (name, ok, detail)

    def run(name, expect, make, check_md5=True):
        d = tempfile.mkdtemp(prefix='readha_test_')
        try:
            p = Path(make(d))
            try:
                ha = mod.READ_HA(p, check_md5=check_md5, min_winlen=MIN_WINLEN, max_winlen=MAX_WINLEN)
                ok, detail = (ha.status == expect), 'status=%s' % ha.status
            except Exception as exc:  # any exception is a failure
                ok, detail = False, 'raised %s: %s' % (type(exc).__name__, exc)
            results.append((name, ok, detail))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    data = np.fromfile(real_file, dtype=np.uint16)
    blob = data.tobytes()
    digest = md5_bytes(blob)

    def mk_ok(d):
        p = Path(d) / 'a.dat'; p.write_bytes(blob)
        (Path(str(p) + '.md5')).write_text('%s  a.dat\n' % digest)
        return p

    def mk_wrong(d):
        p = Path(d) / 'a.dat'; p.write_bytes(blob)
        (Path(str(p) + '.md5')).write_text('%s  a.dat\n' % '0' * 32)
        return p

    def mk_corrupt(d):
        p = Path(d) / 'a.dat'; p.write_bytes(blob)
        (Path(str(p) + '.md5')).write_text('%s  a.dat\n' % digest)
        b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF; p.write_bytes(bytes(b))
        return p

    def mk_missing(d):
        p = Path(d) / 'a.dat'; p.write_bytes(blob)
        return p

    run('md5: correct sidecar      -> accept ', True, mk_ok)
    run('md5: wrong digest         -> reject', False, mk_wrong)
    run('md5: corrupted .dat       -> reject', False, mk_corrupt)
    run('md5: missing sidecar      -> reject', False, mk_missing)

    def mk_empty(d):
        p = Path(d) / 'e.dat'; p.write_bytes(b''); return p

    def mk_junk(d):
        p = Path(d) / 'j.dat'; p.write_bytes(np.full(1000, 500, dtype=np.uint16).tobytes()); return p

    run('edge: empty file          -> reject', False, mk_empty, check_md5=False)
    run('edge: no valid headers    -> reject', False, mk_junk, check_md5=False)
    return results


# ------------------------------------------------------- fingerprint layer
FINGERPRINT_FIELDS = ('file_md5', 'n_words', 'n_boundaries', 'n_pulses', 'n_bad',
                      'n_jmin_minus1', 'winlen_min', 'winlen_max', 'winlen_sum',
                      't_events_first', 't_events_last', 't_events_md5',
                      'pulses_dtype', 'pulses_md5', 'pulses_nonzero_rows', 'jmin_rle')


def fingerprint(raw, spec):
    jmin, pulses, ha = spec
    return {
        'file_md5': md5_bytes(raw.tobytes()),
        'n_words': int(raw.shape[0]),
        'n_boundaries': int(ha.boundaries.shape[0] - 1),
        'n_pulses': int(ha.pulses.shape[0]),
        'n_bad': int((jmin > 0).sum()),
        'n_jmin_minus1': int((jmin < 0).sum()),
        'winlen_min': int(ha.winlen.min()),
        'winlen_max': int(ha.winlen.max()),
        'winlen_sum': int(ha.winlen.sum()),
        't_events_first': float(ha.t_events[0]),
        't_events_last': float(ha.t_events[-1]),
        't_events_md5': md5_bytes(ha.t_events.tobytes()),
        'pulses_dtype': str(ha.pulses.dtype),
        'pulses_md5': md5_bytes(ha.pulses.tobytes()),
        'pulses_nonzero_rows': int(np.count_nonzero(ha.pulses.any(axis=1))),
        'jmin_rle': rle(jmin),
    }


def compare_fingerprints(golden, actual, fname):
    diffs = []
    for key in FINGERPRINT_FIELDS:
        g, a = golden.get(key), actual.get(key)
        if key == 'jmin_rle':
            ge, ae = rle_expand(g), rle_expand(a)
            if ge.shape != ae.shape or not np.array_equal(ge, ae):
                nd = int((ge != ae).sum()) if ge.shape == ae.shape else -1
                d = np.flatnonzero(ge != ae)[:5] if ge.shape == ae.shape else []
                detail = ('%s windows changed' % ('shape %s -> %s' % (list(ge.shape), list(ae.shape))
                                                  if nd < 0 else nd))
                if len(d):
                    detail += '; first: ' + ', '.join('win %d: golden jmin=%d, actual jmin=%d'
                                                      % (int(i), ge[i], ae[i]) for i in d)
                diffs.append('jmin_rle: %s' % detail)
        elif g != a:
            diffs.append('%s: golden %s -> actual %s' % (key, g, a))
    return diffs


# ------------------------------------------------------------------- main
def load_module(path):
    if path is None:
        sys.path.insert(0, str(TEST_DIR))
        import read_ha
        return read_ha
    spec_ = importlib.util.spec_from_file_location('read_ha_under_test', path)
    m = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--read-ha', help='path to the read_ha.py version to test (default: next to this test)')
    ap.add_argument('--file', action='append', help='data file to test (default: all HA_*.dat here)')
    ap.add_argument('--golden', default=str(TEST_DIR / 'test_read_ha_golden.json'))
    ap.add_argument('--regen', action='store_true', help='regenerate the golden fingerprint')
    ap.add_argument('--force', action='store_true', help='with --regen: keep going even if the spec layer fails')
    args = ap.parse_args()

    mod = load_module(args.read_ha)
    src = Path(getattr(mod, '__file__', '?'))
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest() if src.exists() else '?'
    print('module under test: %s (sha256 %s...)' % (src, src_sha[:12]))

    files = [Path(f) for f in args.file] if args.file else sorted(TEST_DIR.glob('HA_*.dat'))
    files = [f for f in files if f.suffix == '.dat']
    if not files:
        print('no data files found'); return 2

    golden = json.load(open(args.golden)) if Path(args.golden).is_file() else None
    if args.regen and golden is None:
        golden = {'files': {}, 'meta': {}}
    all_ok = True

    for fin in files:
        print('== %s ==' % fin.name)
        raw, problems, spec = spec_layer(mod, fin)
        ok1 = not problems
        print('  spec check .......... %s' % ('PASS' if ok1 else 'FAIL'))
        for p in problems:
            print('    - %s' % p)
        all_ok &= ok1

        if args.regen:
            if not ok1 and not args.force:
                print('  regen aborted (spec layer failed; use --force to override)')
                return 2
            if spec is None:
                print('  regen skipped for degenerate file'); continue
            fp = fingerprint(raw, spec)
            golden.setdefault('files', {})[fin.name] = fp
            golden['meta'] = {'min_winlen': MIN_WINLEN, 'max_winlen': MAX_WINLEN,
                              'threshold': JMIN_THRESHOLD, 'read_ha_sha256': src_sha}
            print('  fingerprint recorded (%d jmin runs)' % len(fp['jmin_rle']))
            continue

        results = edge_md5_suite(mod, fin)
        ok2 = all(ok for _, ok, _ in results)
        print('  edge/md5 suite ...... %s' % ('PASS' if ok2 else 'FAIL (%d/%d)' % (
            sum(ok for _, ok, _ in results), len(results))))
        for name, ok, detail in results:
            if not ok:
                print('    - %s : %s' % (name, detail))
        all_ok &= ok2

        if golden is None:
            print('  golden fingerprint .. SKIPPED (no golden file; run --regen)')
            continue
        gfp = golden.get('files', {}).get(fin.name)
        if gfp is None:
            print('  golden fingerprint .. SKIPPED (no entry for %s)' % fin.name)
            continue
        if spec is None:
            print('  golden fingerprint .. FAIL (degenerate file)')
            all_ok = False
            continue
        diffs = compare_fingerprints(gfp, fingerprint(raw, spec), fin.name)
        ok3 = not diffs
        print('  golden fingerprint .. %s' % ('PASS' if ok3 else 'FAIL (%d field(s) differ)' % len(diffs)))
        for d in diffs:
            print('    - %s' % d)
        all_ok &= ok3
        print()

    if args.regen:
        with open(args.golden, 'w') as fh:
            json.dump(golden, fh, indent=1)
        print('golden written to %s' % args.golden)

    print('RESULT: %s' % ('PASS' if all_ok else 'FAIL'))
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
