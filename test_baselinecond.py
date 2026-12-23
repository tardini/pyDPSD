#!/usr/bin/env python
"""Unit test for dpsd_run.BaselineCond (TotalIntegral baseline conditioning).

BaselineCond replaces BaselineCond2. In BaselineCond2 the search for a clean
baseline window was gated behind the branch in which its scan range is always
empty (entered when maxpos > pulse_basestart, while the scan
range(maxpos, pulse_basestart) needs maxpos < pulse_basestart), so the search
never ran and those pulses kept newpulse_len = 0, collapsing their
TotalIntegral to ~0.5*(first + last row sample). BaselineCond makes the
search reachable and uses the standard integration length as fallback.
The author has since removed BaselineCond2 from dpsd_run.py (commit b06edca);
this test reconstructs its behaviour in-test (faithful to git 8143bc0) to pin
the difference.

Contract pinned here (against an independent re-implementation of the
intended algorithm, and against the reconstructed pre-fix behaviour):

1. FAST DECAY   peak early, baseline clean soon:
                integration ends at max(max_lg, first clean window + bl_start/2);
                the old code always used the fixed cut here
2. SLOW TAIL    first clean window beyond the long gate:
                integration ends at first clean window + bl_start/2 (> max_lg),
                TotalIntegral below the old fixed cut
3. LATE PEAK    maxpos > pulse_basestart (no clean window fits behind the peak):
                standard integration length pulse_len - bl_start/2;
                the old code instead produced the degenerate ~0 value
4. NO RETURN    pulse never returns to baseline: fallback, identical to the
                old fixed cut
5. EQUALITY     maxpos == pulse_basestart: empty scan range, fallback
                (newpulse_len is never 0, the old degenerate case is
                structurally impossible)

Synthetic geometry mirrors settings/default.json at the time of writing
(window 50 samples, bl_start 7, long gate 14, max_diff 20) but is
self-contained: the test validates the function, not the settings.

Run: python test_baselinecond.py          (~20 s, numba compiles BaselineCond)
"""
import sys
import numpy as np
import dpsd_run

# synthetic geometry (self-contained, mirrors settings/default.json)
W         = 50      # window length
BL_START  = 7       # baseline window length
MAX_DIFF  = 20.0    # max |window mean - pre-pulse baseline| for 'clean'
LG        = 14      # long gate
BLH       = BL_START // 2
PBASE     = W - BL_START    # 43: last valid start of a baseline window


def trapz_ref(pulse, npl):
# replicates the integration at the end of BaselineCond/BaselineCond2
    s = np.float32(0.0)
    for j in range(1, npl - 1):
        s += pulse[j]
    s += np.float32(0.5) * (pulse[0] + pulse[npl - 1])
    return np.float32(s)


def old_ti(pulse, maxpos):
# faithful re-implementation of the removed BaselineCond2 (git 8143bc0):
# its else-branch search could never execute, so late peaks kept
# newpulse_len = 0; the endpoint index -1 then reaches the zero padding
# at the end of the row.
    newpulse_len = 0
    if PBASE >= maxpos:
        newpulse_len = W - BLH
    else:
        aver1 = np.mean(pulse[:BL_START])       # computed, never used
        for j in range(maxpos, PBASE):          # always empty in this branch
            pass
    s = np.float32(0.0)
    for j in range(1, newpulse_len - 1):
        s += pulse[j]
    s += np.float32(0.5) * (pulse[0] + pulse[newpulse_len - 1])
    return np.float32(s)


def intended_npl(pulse, maxpos, max_lg):
# independent re-implementation of the intended (reachable) algorithm
    npl = W - BLH                                            # fallback
    if PBASE >= maxpos:
        aver1 = np.mean(pulse[:BL_START])
        for j in range(maxpos, PBASE):
            if abs(np.mean(pulse[j:j + BL_START]) - aver1) < MAX_DIFF:
                npl = max_lg if max_lg > j + BLH else j + BLH
                break
    return npl


def run(pulses, maxpos, max_lg):
    pulse_len = np.full(len(pulses), W, dtype=np.int64)
    return dpsd_run.BaselineCond(BL_START, MAX_DIFF, np.array(pulses, dtype=np.float32),
                                 pulse_len, np.array(maxpos, dtype=np.int64),
                                 np.array(max_lg, dtype=np.int64))


def make_pulses():
# 1: baseline 0..6, rise at 7, peak at 9, fast exp decay, clean from ~j=15
    pA = np.zeros(W, dtype=np.float32)
    pA[7], pA[8], pA[9] = 300, 800, 1000
    for j in range(10, 20):
        pA[j] = np.float32(900 * np.exp(-(j - 9) / 2.0))
# 2: same rise, slow exp decay filling the window (clean only near the end)
    pS = np.zeros(W, dtype=np.float32)
    pS[7], pS[8], pS[9] = 300, 800, 1000
    for j in range(10, W):
        pS[j] = np.float32(900 * np.exp(-(j - 9) / 8.0))
# 3: truncated pulse, still rising at the window end (late peak)
    pB = np.arange(W, dtype=np.float32) * np.float32(50)
# 4: offset step, never returns to baseline
    pC = np.zeros(W, dtype=np.float32)
    pC[7:] = 500.0
# 5: peak exactly at pulse_basestart (equality edge)
    pD = np.zeros(W, dtype=np.float32)
    for j in range(7, W):
        pD[j] = np.float32(1000 - 15 * abs(j - PBASE))
    return [pA, pS, pB, pC, pD]


def main():
    print('module under test: dpsd_run.BaselineCond (pre-fix behaviour reconstructed in-test)')
    pulses = make_pulses()
    maxpos = [int(np.argmax(p)) for p in pulses]
    max_lg = [m + LG for m in maxpos]
    ti_new = np.array(run(pulses, maxpos, max_lg))
    ti_old = np.array([old_ti(p, m) for p, m in zip(pulses, maxpos)])

    npls = [intended_npl(p, m, g) for p, m, g in zip(pulses, maxpos, max_lg)]
    checks = [
        ('1 fast decay: cut at max_lg floor (old: fixed cut)',
         npls[0] == max_lg[0] and ti_new[0] == trapz_ref(pulses[0], npls[0])
         and ti_old[0] == trapz_ref(pulses[0], W - BLH)),
        ('2 slow tail: cut beyond max_lg (new < old fixed cut)',
         npls[1] > max_lg[1] and ti_new[1] == trapz_ref(pulses[1], npls[1])
         and ti_old[1] == trapz_ref(pulses[1], W - BLH) and ti_new[1] < ti_old[1]),
        ('3 late peak: standard cut (old: degenerate fallback)',
         npls[2] == W - BLH and ti_new[2] == trapz_ref(pulses[2], W - BLH)
         and ti_old[2] == np.float32(0.5 * (pulses[2][0] + pulses[2][-1]))),
        ('4 no return to baseline: fallback == old fixed cut',
         npls[3] == W - BLH and ti_new[3] == ti_old[3] == trapz_ref(pulses[3], W - BLH)),
        ('5 maxpos == pulse_basestart: fallback, no degenerate case',
         npls[4] == W - BLH and ti_new[4] == ti_old[4] == trapz_ref(pulses[4], W - BLH)),
    ]

    all_ok = True
    for lbl, ok in checks:
        all_ok &= bool(ok)
        print('  %-55s %s' % (lbl, 'PASS' if ok else 'FAIL'))

    print('RESULT: %s' % ('PASS' if all_ok else 'FAIL'))
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
