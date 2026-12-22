import hashlib
import logging
import numpy as np
import numba as nb

fmt = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s: %(message)s', '%H:%M:%S')
logger = logging.getLogger('read_HA')
hnd = logging.StreamHandler()
hnd.setFormatter(fmt)
logger.addHandler(hnd)
logger.setLevel(logging.INFO)

md5_chunk = 1 << 23 # 16 MB per md5 chunk
bd_chunk  = 1 << 23 # 8M words per boundary-detection chunk


@nb.njit
def adcsample(raw):
    # Decode one raw ADC word into the signed pulse value
    val = np.int32(raw) - 32768
    if val > 8192: # Out of range: wrap around
        val -= 16384
    return -val


@nb.njit
def minTension(rawdata, j0, L):
    # Best alignment j of the de-interleaved pulse rawdata[j0:j0+L]:
    # s[2m] = rawdata[j0+1+2j+2m], s[2m+1] = rawdata[j0+2m], m = 0..N-1, N = L//2 - j.
    # Returns (jmin, normalised tension), building no temporaries.
    len0 = L // 2
    min_tens = 1e8
    jmin = -1
    for j in range(3):
        N = len0 - j
        if N <= 0: # Too few samples for this alignment
            continue
        sq = 0
        for t in range(2*N - 1):
            if t % 2 == 0:
                d = adcsample(rawdata[j0 + 1 + 2*j + t]) - adcsample(rawdata[j0 + t])
            else:
                d = adcsample(rawdata[j0 + t - 1]) - adcsample(rawdata[j0 + 2*j + t + 2])
            d64 = np.int64(d)
            sq += d64 * d64
        tens = sq / (2*N - 1) # Normalise: shorter alignments must not win by construction
        if tens < min_tens:
            min_tens = tens
            jmin = j
    return jmin, min_tens


@nb.njit(parallel=True)
def raw2pulse(max_winlen, win_start, pulse_len, rawdata):
    # De-interleave each window into its best-aligned pulse, decoding the raw
    # ADC words on the fly (only the analysed samples are touched).
    # Windows with faulty ADC synchronisation (jmin > 0) are flagged in indBad.
    n_pulses = win_start.shape[0]
    pulses = np.zeros((n_pulses, max_winlen), dtype=np.int32)
    indBad = np.zeros(n_pulses, dtype=np.bool_)
    for jwin in nb.prange(n_pulses):
        j0 = win_start[jwin]
        L  = pulse_len[jwin]
        jmin, tens = minTension(rawdata, j0, L)
        if jmin > 0:
            indBad[jwin] = True
        if jmin < 0:
            continue
        N = L // 2 - jmin
        for m in range(N):
            pulses[jwin, 2*m]   = adcsample(rawdata[j0 + 1 + 2*jmin + 2*m])
            pulses[jwin, 2*m+1] = adcsample(rawdata[j0 + 2*m])
    return indBad, pulses


class READ_HA:


    def __init__(self, fin, check_md5=False, min_winlen=0, max_winlen=None):

        self.status = True
        logger.info('Reading binary %s', fin)
        if not fin.is_file():
            logger.error('File %s not found', fin)
            self.status = False
            return
        if check_md5:
            fmd5 = fin.parent / (fin.name + '.md5')
            if not fmd5.is_file(): # The sidecar is created when the file is archived
                logger.error('File %s not found', fmd5)
                self.status = False
                return
        if fin.stat().st_size == 0: # np.memmap cannot map an empty file
            logger.error('File %s is empty', fin)
            self.status = False
            return
        data = np.memmap(fin, dtype=np.uint16, mode='r') # Mapped, not loaded: pages are read on demand
        if check_md5: # Verify against the archived md5
            md5 = hashlib.md5()
            for k0 in range(0, data.shape[0], md5_chunk):
                md5.update(memoryview(data[k0:k0 + md5_chunk]))
            with open(fmd5, 'r') as fmd5h:
                md5_arch = fmd5h.readline().split()
            if len(md5_arch) == 0 or md5.hexdigest() != md5_arch[0].lower():
                logger.error('md5 mismatch for %s: computed %s, archived %s', fin, md5.hexdigest(), md5_arch[0] if len(md5_arch) > 0 else '(empty)')
                self.status = False
                return
            logger.info('md5 check OK for %s', fin)

        logger.info('Getting t_diff and win_len')
# The counter condition is the selective one: apply the marker conditions only
# to its candidates, chunk-wise to keep the temporaries small
        parts = []
        for k0 in range(0, data.shape[0] - 3, bd_chunk):
            k1 = min(k0 + bd_chunk, data.shape[0] - 3)
            d = data[k0:k1 + 3]
            (lc, ) = np.where(d[1:-2] + 1 == d[3:]) # uint16 arithmetic wraps like the hardware counter
            if lc.shape[0] > 0:
                g = lc + k0
                (ok, ) = np.where((data[g] < 3) & (data[g + 2] < 3)) # uint16: >= 0 is vacuous
                parts.append(g[ok])
        if len(parts) > 0:
            (boundaries, ) = (np.concatenate(parts), )
        else:
            boundaries = np.empty(0, dtype=np.int64)
        if boundaries.shape[0] == 0:
            logger.error('No valid pulse headers in %s', fin)
            self.status = False
            return

        tdiff = data[boundaries + 3].astype(np.uint32) + data[boundaries].astype(np.uint32)*32768

        self.boundaries = np.append(boundaries, len(data)) # Retain final pulse too
        winlen = np.diff(self.boundaries) - 4

        logger.debug('Skipped %d pulses with odd window length', np.count_nonzero(winlen %2 == 1))
        logger.info('Skipped %d pulses with window length <= 0', np.count_nonzero(winlen <= 0))

        (ind_ok, ) = np.where((winlen %2 == 0) & (winlen > min_winlen))
        self.winlen = winlen[ind_ok]
        if self.winlen.shape[0] == 0:
            logger.error('No pulses with valid window length in %s', fin)
            self.status = False
            return

        win_start = boundaries[ind_ok] + 4

        n_pulses = len(self.winlen)

        if max_winlen is None:
            max_winlen = np.max(self.winlen)

        pulse_len = np.minimum(self.winlen, max_winlen)

# Entry-inversion observed by Luca Giacomelli
        logger.info('Sorting faulty ADC synchronisation')
        indBad, self.pulses = raw2pulse(max_winlen, win_start, pulse_len, data)
        del data # Release the mapping: only the pulses are needed downstream
        n_sorted = np.count_nonzero(indBad)
        logger.info('Sorted ADC for %d points out of %d', n_sorted, win_start.shape[0])

        self.t_events = (1e-8*np.cumsum(tdiff, dtype=np.int64))[ind_ok] # int64: avoids float32 rounding drift and uint32 overflow
        logger.debug('Min winlen %d %d', np.min(winlen), np.min(self.winlen))
