#!/usr/bin/env python3
"""OrfSleuth - a self-training prokaryotic / viral CDS finder.

Everything is learned from the input sequence: the stop-codon set (the
genetic code), a mixture of dicodon coding models scored as log-odds
against the whole-sequence background, a start-codon / upstream motif
model, and the gene layout, chosen by a dynamic program over the open
reading frames of all six frames.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

T0 = time.time()

# codon ids: A=0 C=1 G=2 T=3, id = b0*16 + b1*4 + b2
TAA, TAG, TGA = 48, 50, 56
ATG, GTG, TTG = 14, 46, 62
START_CODONS = (ATG, GTG, TTG)
NCOD, NHEX = 64, 4096

W_UP = 24           # upstream window of the start model
MIN_GENE_NT = 90    # shortest emitted gene, stop codon included

LUT = np.full(256, 4, dtype=np.uint8)
for _s, _v in (("Aa", 0), ("Cc", 1), ("Gg", 2), ("TtUu", 3)):
    for _ch in _s:
        LUT[ord(_ch)] = _v

VERBOSE = bool(os.environ.get("ORFSLEUTH_VERBOSE"))


def log(msg):
    if VERBOSE:
        sys.stderr.write("[orfsleuth %6.1fs] %s\n" % (time.time() - T0, msg))
        sys.stderr.flush()


class P:
    LAM = 0.03           # per-codon cost (re-centres the coding log-odds)
    T0_SCORE = 3.0       # score a gene must beat to be worth calling
    SQPEN = 0.8          # penalty ~ sqrt(codons): the score noise scale
    OPEN5 = -2.0         # prior for a gene whose start is off the contig
    MAXOV = 90           # largest tolerated overlap of two called genes
    OVPEN = 0.06         # penalty per overlapping base
    TRAIN_MINLEN = 300   # ORF length used to bootstrap the coding model
    ITERS = 3            # re-training rounds
    FILL_T = -20.0       # score threshold when filling an empty stretch
    FILL_MINLEN = 150    # shortest gene used to fill a stretch
    FILL_FRAC = 0.45     # share of the empty stretch it must cover
    SMALL_MAX = 400000   # a genome this small is treated as virus-like
    KMIX = 3             # coding models in the mixture
    MIXPEN = 0.0         # extra penalty for the mixture maximum


for _k in ("LAM", "T0_SCORE", "OPEN5", "MAXOV", "OVPEN", "TRAIN_MINLEN",
           "ITERS", "KMIX", "MIXPEN", "FILL_T", "FILL_MINLEN", "FILL_FRAC",
           "SMALL_MAX", "SQPEN"):
    _v = os.environ.get("ORFSLEUTH_" + _k)
    if _v:
        setattr(P, _k, type(getattr(P, _k))(float(_v)))


# --------------------------------------------------------------------- input
def read_fasta(path):
    names, seqs = [], []
    cur, parts = None, []
    with open(path, "rb") as fh:
        for line in fh:
            if line[:1] == b">":
                if cur is not None:
                    names.append(cur)
                    seqs.append(b"".join(parts))
                head = line[1:].split()
                cur = head[0].decode("ascii", "replace") if head else "unnamed"
                parts = []
            elif cur is not None:
                parts.append(line.strip())
    if cur is not None:
        names.append(cur)
        seqs.append(b"".join(parts))
    return names, seqs


class Contig:
    __slots__ = ("name", "n", "seq", "_cod", "_hx", "gc")

    def __init__(self, name, raw):
        self.name = name
        arr = LUT[np.frombuffer(raw, dtype=np.uint8)]
        self.n = int(arr.size)
        rc = (3 - arr.astype(np.int16))
        rc[arr == 4] = 4
        self.seq = (arr, np.ascontiguousarray(rc[::-1].astype(np.uint8)))
        self._cod = [None, None]
        self._hx = [None, None]
        nb = int((arr < 4).sum())
        self.gc = float(((arr == 1) | (arr == 2)).sum()) / nb if nb else 0.5

    def cod(self, s):
        if self._cod[s] is None:
            self._build(s)
        return self._cod[s]

    def hx(self, s):
        if self._hx[s] is None:
            self._build(s)
        return self._hx[s]

    def _build(self, s):
        e = self.seq[s]
        n = e.size
        if n < 3:
            self._cod[s] = np.zeros(0, dtype=np.int32)
            self._hx[s] = np.zeros(0, dtype=np.int32)
            return
        b = np.minimum(e, 3).astype(np.int32)
        cod = b[0:n - 2] * 16 + b[1:n - 1] * 4 + b[2:n]
        bad = e >= 4
        if bad.any():
            cod[bad[0:n - 2] | bad[1:n - 1] | bad[2:n]] = -1
        m = cod.size
        if m > 3:
            hx = cod[0:m - 3] * NCOD + cod[3:]
            inv = (cod[0:m - 3] < 0) | (cod[3:] < 0)
            if inv.any():
                hx[inv] = -1
        else:
            hx = np.zeros(0, dtype=np.int32)
        self._cod[s] = cod
        self._hx[s] = hx

    def free(self):
        self._cod = [None, None]
        self._hx = [None, None]


def ragged(starts, lengths, step=1):
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(lengths)
    off = np.repeat(ends - lengths, lengths)
    base = np.repeat(starts, lengths)
    return base + (np.arange(total, dtype=np.int64) - off) * step


def group_argmax(keys, vals):
    if keys.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((vals, keys))
    ks = keys[order]
    brk = np.flatnonzero(ks[1:] != ks[:-1])
    last = np.concatenate((brk, [ks.size - 1]))
    return order[last]


# --------------------------------------------------------------------- model
def dicodon_logodds(c3c, c6c, c3b, c6b, m_cond=20.0):
    """Log-odds of every dicodon: coding model against the background."""
    p3c = (c3c + 1.0) / (c3c.sum() + NCOD)
    p3b = (c3b + 1.0) / (c3b.sum() + NCOD)
    lo3 = np.log(p3c) - np.log(p3b)
    r6c = c6c.reshape(NCOD, NCOD).astype(np.float64)
    r6b = c6b.reshape(NCOD, NCOD).astype(np.float64)
    cc = (r6c + m_cond * p3c[None, :]) / (r6c.sum(1, keepdims=True) + m_cond)
    cb = (r6b + m_cond * p3b[None, :]) / (r6b.sum(1, keepdims=True) + m_cond)
    return (lo3[:, None] + np.log(cc) - np.log(cb)).reshape(NHEX)


class Model:
    """A mixture of coding models plus one shared start model."""

    __slots__ = ("L", "Ls", "prior", "stype", "pwm", "mean_coding", "ngene")

    def __init__(self):
        self.L = np.zeros((1, NHEX), dtype=np.float32)
        self.Ls = np.zeros((1, NHEX), dtype=np.float32)
        self.prior = np.zeros(1, dtype=np.float64)
        self.stype = np.full(NCOD, -9.0, dtype=np.float32)
        for c in START_CODONS:
            self.stype[c] = 0.0
        self.pwm = np.zeros((W_UP, 5), dtype=np.float32)
        self.mean_coding = 0.0
        self.ngene = 0

    @property
    def k(self):
        return self.L.shape[0]

    def set_mixture(self, comps, c3b, c6b):
        """comps: list of (codon counts, dicodon counts) per component."""
        comps = [c for c in comps if c[1].sum() >= 300]
        if not comps:
            comps = [(np.zeros(NCOD, dtype=np.int64), np.zeros(NHEX, dtype=np.int64))]
        Ls = []
        pri = []
        tots = np.array([float(c[1].sum()) for c in comps])
        wts = tots / tots.sum()
        mc = 0.0
        for (c3c, c6c), w in zip(comps, wts):
            L = dicodon_logodds(c3c, c6c, c3b, c6b)
            Ls.append(L)
            pri.append(np.log(max(w, 1e-6)) - P.MIXPEN)
            t = float(c6c.sum())
            if t:
                mc += w * float((L * (c6c / t)).sum())
        self.L = np.asarray(Ls, dtype=np.float32)
        self.Ls = (self.L - np.float32(P.LAM))
        self.prior = np.asarray(pri, dtype=np.float64)
        self.mean_coding = mc


# ---------------------------------------------------------- frame machinery
def frame_scores(ct, s, f, L):
    """Codon ids and per-model prefix sums of the dicodon log-odds."""
    cod = ct.cod(s)
    hx = ct.hx(s)
    ncod = (cod.size - f + 2) // 3 if cod.size > f else 0
    K = L.shape[0]
    if ncod <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros((K, 1), dtype=np.float64)
    idx = f + 3 * np.arange(ncod, dtype=np.int64)
    cf = cod[idx]
    nh = int(np.searchsorted(idx, hx.size))
    sc = np.zeros((K, ncod), dtype=np.float64)
    if nh:
        h = hx[idx[:nh]]
        v = h >= 0
        blk = L[:, np.where(v, h, 0)]
        if not v.all():
            blk = np.where(v[None, :], blk, 0.0)
        sc[:, :nh] = blk
    cum = np.zeros((K, ncod + 1), dtype=np.float64)
    np.cumsum(sc, axis=1, out=cum[:, 1:])
    return cf, cum


def frame_stops(cf, stopmask):
    return np.flatnonzero(stopmask[np.maximum(cf, 0)] | (cf < 0))


def make_stopmask(stops):
    m = np.zeros(NCOD, dtype=bool)
    for c in stops:
        m[c] = True
    return m


# ----------------------------------------------------------- bootstrap ORFs
def collect_long_orfs(contigs, stopmask, minlen):
    out = []
    for ci, ct in enumerate(contigs):
        for s in (0, 1):
            cod = ct.cod(s)
            if cod.size < 3:
                continue
            for f in (0, 1, 2):
                ncod = (cod.size - f + 2) // 3 if cod.size > f else 0
                if ncod <= 0:
                    continue
                cf = cod[f + 3 * np.arange(ncod, dtype=np.int64)]
                stops = frame_stops(cf, stopmask)
                if stops.size < 2:
                    continue
                kb = stops[:-1] + 1
                ke = stops[1:]
                ln = (ke - kb + 1) * 3
                keep = ln >= minlen
                if not keep.any():
                    continue
                kb, ke, ln = kb[keep], ke[keep], ln[keep]
                p0 = f + 3 * kb
                p1 = f + 3 * ke + 2
                if s == 0:
                    left, right = p0 + 1, p1 + 1
                else:
                    left, right = ct.n - p1, ct.n - p0
                for j in range(kb.size):
                    out.append((int(ln[j]), ci, s, f, int(kb[j]), int(ke[j]),
                                int(left[j]), int(right[j])))
    out.sort(key=lambda r: -r[0])
    return out


def pick_nonoverlapping(contigs, orfs, max_frac=0.25):
    occ = {}
    chosen = []
    for rec in orfs:
        ln, ci = rec[0], rec[1]
        left, right = rec[6], rec[7]
        o = occ.get(ci)
        if o is None:
            o = np.zeros(contigs[ci].n + 1, dtype=bool)
            occ[ci] = o
        seg = o[left - 1:right]
        if seg.size and int(seg.sum()) > max_frac * ln:
            continue
        seg[:] = True
        chosen.append(rec)
    return chosen


def region_indices(contigs, regions):
    """Group coding spans by (contig, strand) and return codon index arrays."""
    by = {}
    for rec in regions:
        ci, s, f, kb, ke = rec[1], rec[2], rec[3], rec[4], rec[5]
        by.setdefault((ci, s), []).append((f + 3 * kb, ke - kb))
    out = {}
    for key, lst in by.items():
        st = np.array([a for a, _ in lst], dtype=np.int64)
        ln = np.array([b for _, b in lst], dtype=np.int64)
        out[key] = ragged(st, ln, 3)
    return out


def count_regions(contigs, regions):
    c3 = np.zeros(NCOD, dtype=np.int64)
    c6 = np.zeros(NHEX, dtype=np.int64)
    for (ci, s), idx in region_indices(contigs, regions).items():
        ct = contigs[ci]
        cod = ct.cod(s)
        hx = ct.hx(s)
        idx = idx[idx < cod.size]
        v = cod[idx]
        v = v[v >= 0]
        if v.size:
            c3 += np.bincount(v, minlength=NCOD)
        h = hx[idx[idx < hx.size]]
        h = h[h >= 0]
        if h.size:
            c6 += np.bincount(h, minlength=NHEX)
    return c3, c6


def background_counts(contigs):
    c3 = np.zeros(NCOD, dtype=np.int64)
    c6 = np.zeros(NHEX, dtype=np.int64)
    for ct in contigs:
        for s in (0, 1):
            cod = ct.cod(s)
            hx = ct.hx(s)
            if cod.size:
                v = cod[cod >= 0]
                if v.size:
                    c3 += np.bincount(v, minlength=NCOD)
            if hx.size:
                h = hx[hx >= 0]
                if h.size:
                    c6 += np.bincount(h, minlength=NHEX)
    return c3, c6


# ------------------------------------------------------- genetic code probe
def masked_frame(ct, s, f, L, x):
    """Frame arrays with every dicodon that contains codon `x` masked out.

    Returns the in-frame occurrence mask of `x`, the prefix count of
    unmasked codons and the prefix sum of their coding log-odds.  The model
    was trained with `x` as a stop codon, so dicodons containing `x` carry
    no information and must not enter any average.
    """
    cf, cum0 = frame_scores(ct, s, f, L)
    n = cf.size
    isx = cf == x
    bad = isx.copy()
    if n > 1:
        bad[:-1] |= isx[1:]
    cw = np.zeros(n + 1)
    np.cumsum((~bad).astype(np.float64), out=cw[1:])
    cs = np.zeros(n + 1)
    if n:
        np.cumsum(np.where(bad, 0.0, np.diff(cum0[0])), out=cs[1:])
    return isx, cw, cs, n


def probe_codon(contigs, model, perm_orfs, x, bgfreq, win=14):
    """Test whether codon `x` terminates translation.

    `perm_orfs` are the long ORFs found with TAA as the only stop codon.
    In a coding frame there is no in-frame TAA inside a gene, so these
    stretches are essentially whole genes - and they are *not* broken up by
    a reassigned TGA or TAG.  The best-scoring, mutually non-overlapping
    ones are taken as confident coding regions (scored with `x` masked, so
    that regions rich in `x` are not thrown out by a model that has never
    seen them).

    Two statistics are measured inside those regions:

    * `dr` - the in-frame density of `x`, divided by the frequency of `x`
      in the input as a whole.  A sense codon occurs in frame at close to
      its composition frequency; a stop codon only appears where a region
      happens to run across a gene end, an order of magnitude less often.
      Dividing by the background frequency makes this GC-independent.
    * `fa` - the share of those occurrences after which the coding signal
      continues (14 codons).  A real stop is followed by 3'-UTR or
      intergenic DNA.

    Their product is the evidence used for the decision.
    """
    body = max(0.15, model.mean_coding)
    thr = 0.30 * body
    groups = {}
    for rec in perm_orfs:
        groups.setdefault((rec[1], rec[2], rec[3]), []).append(rec)
    good = []
    for (ci, s, f), lst in groups.items():
        isx, cw, cs, n = masked_frame(contigs[ci], s, f, model.L, x)
        for rec in lst:
            kb, ke = rec[4], rec[5]
            if ke >= n:
                continue
            w = cw[ke] - cw[kb]
            if w < 40 or (cs[ke] - cs[kb]) / w < 0.6 * body:
                continue
            good.append(rec)
    if not good:
        return None
    good.sort(key=lambda r: -r[0])
    keep = pick_nonoverlapping(contigs, good)
    groups2 = {}
    for rec in keep:
        groups2.setdefault((rec[1], rec[2], rec[3]), []).append(rec)
    ncod = nx = nw = nok = 0
    for (ci, s, f), lst in groups2.items():
        isx, cw, cs, n = masked_frame(contigs[ci], s, f, model.L, x)
        if n < 2 * win + 4:
            continue
        hits = []
        for rec in lst:
            kb, ke = rec[4], rec[5]
            if ke >= n:
                continue
            ncod += ke - kb
            nx += int(isx[kb:ke].sum())
            lo, hi = kb + win + 1, ke - win - 1
            if hi > lo:
                hits.append(np.flatnonzero(isx[lo:hi]) + lo)
        if not hits:
            continue
        k = np.concatenate(hits)
        if k.size == 0:
            continue
        wa = cw[k + win + 1] - cw[k + 1]
        wb = cw[k - 1] - cw[k - win - 1]
        ok = (wa >= 6) & (wb >= 6)
        if not ok.any():
            continue
        k, wa = k[ok], wa[ok]
        ma = (cs[k + win + 1] - cs[k + 1]) / wa
        nw += int(k.size)
        nok += int((ma > thr).sum())
    dens = nx / ncod if ncod else 0.0
    dr = dens / bgfreq if bgfreq > 0 else 0.0
    fa = nok / nw if nw else 0.0
    return {"nx": nx, "ncod": ncod, "nw": nw, "dr": dr, "fa": fa, "ev": dr * fa}


def detect_stops(contigs, c3b, c6b):
    """Decide which of TGA / TAG actually terminate translation."""
    stops = [TAA, TAG, TGA]
    if sum(ct.n for ct in contigs) < 25000:
        return stops          # too little sequence to tell
    model = bootstrap_model(contigs, make_stopmask(stops), c3b, c6b)
    if model is None or model.mean_coding < 0.08:
        log("code probe: no usable model, assuming the standard code")
        return stops
    perm = collect_long_orfs(contigs, make_stopmask([TAA]), 900)
    if not perm:
        return stops
    tot = float(c3b.sum())
    for cand in (TGA, TAG):
        st = probe_codon(contigs, model, perm, cand,
                         float(c3b[cand]) / tot if tot else 0.0)
        if st is None:
            continue
        log("code probe %d: nx=%d/%d dens-ratio=%.2f coding-after=%.3f "
            "evidence=%.3f" % (cand, st["nx"], st["ncod"], st["dr"],
                               st["fa"], st["ev"]))
        if st["nx"] >= 12 and st["nw"] >= 8 and st["ev"] >= 0.16:
            stops.remove(cand)
            log("  -> codon %d read as a sense codon" % cand)
    return stops


def bootstrap_model(contigs, stopmask, c3b, c6b, with_orfs=False):
    total = sum(ct.n for ct in contigs)
    minlen = P.TRAIN_MINLEN if total >= 150000 else 240
    orfs = collect_long_orfs(contigs, stopmask, minlen)
    if len(orfs) < 20:
        orfs = collect_long_orfs(contigs, stopmask, 150)
    chosen = pick_nonoverlapping(contigs, orfs) if orfs else []
    c3c, c6c = count_regions(contigs, chosen) if chosen else (None, None)
    if not chosen or c6c.sum() < 400:
        return (None, []) if with_orfs else None
    m = Model()
    m.set_mixture([(c3c, c6c)], c3b, c6b)
    m.ngene = len(chosen)
    return (m, chosen) if with_orfs else m


# ------------------------------------------------------------ start / RBS
def upstream_scores(ct, s, nt_pos, pwm):
    e = ct.seq[s]
    out = np.zeros(nt_pos.size, dtype=np.float64)
    if nt_pos.size == 0:
        return out
    for j in range(W_UP):
        q = nt_pos - W_UP + j
        ok = q >= 0
        b = e[np.where(ok, q, 0)]
        out += np.where(ok, pwm[j][b], 0.0)
    return out


def train_start_model(contigs, starts, bgnt):
    cnt = np.zeros((W_UP, 4), dtype=np.float64)
    stc = np.zeros(NCOD, dtype=np.float64)
    nall = 0
    by = {}
    for g in starts:
        if g[3]:
            continue
        by.setdefault((g[0], g[1]), []).append(g[2])
    for (ci, s), lst in by.items():
        ct = contigs[ci]
        e = ct.seq[s]
        pos = np.array(lst, dtype=np.int64)
        v = ct.cod(s)[pos]
        v = v[v >= 0]
        if v.size:
            stc += np.bincount(v, minlength=NCOD)
        nall += pos.size
        for j in range(W_UP):
            q = pos - W_UP + j
            q = q[q >= 0]
            b = e[q]
            b = b[b < 4]
            if b.size:
                cnt[j] += np.bincount(b, minlength=4)
    m = np.zeros((W_UP, 5), dtype=np.float32)
    if nall >= 80:
        for j in range(W_UP):
            tot = cnt[j].sum()
            p = (cnt[j] + 6.0 * bgnt) / (tot + 6.0)
            m[j, :4] = np.log(p) - np.log(bgnt)
    st = np.full(NCOD, -9.0, dtype=np.float32)
    tots = sum(stc[c] for c in START_CODONS)
    if tots >= 40:
        vals = {c: float(np.log((stc[c] + 5.0) / (tots + 15.0))) for c in START_CODONS}
        mx = max(vals.values())
        for c in START_CODONS:
            st[c] = vals[c] - mx
    else:
        for c in START_CODONS:
            st[c] = 0.0
    return st, m


# -------------------------------------------------------- candidate genes
def contig_candidates(ct, model, stopmask):
    """The best-scoring candidate gene of every ORF on one contig."""
    lefts, rights, strands, scores, emits, comps = [], [], [], [], [], []
    prior = model.prior[:, None]
    for s in (0, 1):
        if ct.cod(s).size < MIN_GENE_NT:
            continue
        for f in (0, 1, 2):
            cf, cum = frame_scores(ct, s, f, model.Ls)
            ncod = cf.size
            if ncod < 10:
                continue
            stops = frame_stops(cf, stopmask)
            sk = np.flatnonzero((cf == ATG) | (cf == GTG) | (cf == TTG))
            if stops.size:
                seg = np.searchsorted(stops, sk, side="left")
                kE = np.where(seg < stops.size,
                              stops[np.minimum(seg, stops.size - 1)], ncod)
            else:
                kE = np.full(sk.size, ncod, dtype=np.int64)
            p_start = f + 3 * sk
            p_end = f + 3 * np.where(kE < ncod, kE, ncod - 1) + 2
            keep = (p_end - p_start + 1) >= MIN_GENE_NT
            sk, kE = sk[keep], kE[keep]
            p_start, p_end = p_start[keep], p_end[keep]
            kE0 = int(stops[0]) if stops.size else ncod
            lc0 = kE0 if kE0 < ncod else ncod - 1
            p_end0 = f + 3 * lc0 + 2
            open_ok = (p_end0 - f + 1) >= MIN_GENE_NT
            nreg = sk.size
            if nreg == 0 and not open_ok:
                continue
            if open_ok:
                sk = np.append(sk, 0)
                kE = np.append(kE, kE0)
                p_start = np.append(p_start, f)
                p_end = np.append(p_end, p_end0)
            cmat = cum[:, kE] - cum[:, sk] + prior
            comp = np.argmax(cmat, axis=0)
            tot = cmat[comp, np.arange(comp.size)]
            if nreg:
                tot[:nreg] += (model.stype[cf[sk[:nreg]]]
                               + upstream_scores(ct, s, p_start[:nreg], model.pwm))
            if open_ok:
                tot[nreg] += P.OPEN5
            if P.SQPEN:
                # a length prior: the score noise of an ORF grows with
                # sqrt(length), so short ORFs need a relatively higher
                # score.  An ORF cut by the contig edge is exempt - its
                # true length is unknown and at least what is visible.
                pen = P.SQPEN * np.sqrt(np.maximum(1, kE - sk + 1))
                if open_ok:
                    pen[nreg] = 0.0
                tot -= pen
            best = group_argmax(kE.astype(np.int64), tot)
            sk, kE = sk[best], kE[best]
            p_start, p_end = p_start[best], p_end[best]
            tot, comp = tot[best], comp[best]
            emit = kE < ncod
            sel = np.flatnonzero(emit)
            if sel.size:
                emit = emit.copy()
                emit[sel] = cf[kE[sel]] >= 0
            if s == 0:
                left, right = p_start + 1, p_end + 1
            else:
                left, right = ct.n - p_end, ct.n - p_start
            lefts.append(left)
            rights.append(right)
            strands.append(np.full(left.size, s, dtype=np.int8))
            scores.append(tot)
            emits.append(emit)
            comps.append(comp)
    if not lefts:
        return None
    return {
        "left": np.concatenate(lefts).astype(np.int64),
        "right": np.concatenate(rights).astype(np.int64),
        "strand": np.concatenate(strands),
        "score": np.concatenate(scores).astype(np.float64),
        "emit": np.concatenate(emits),
        "comp": np.concatenate(comps).astype(np.int32),
    }


def select_genes(cand):
    """Max-weight chain of candidates, with a penalty for overlaps."""
    if cand["left"].size == 0:
        return np.zeros(0, dtype=np.int64)
    w_all = cand["score"] - P.T0_SCORE
    keep = np.flatnonzero(w_all > 0)
    if keep.size == 0:
        return np.zeros(0, dtype=np.int64)
    left = cand["left"][keep]
    right = cand["right"][keep]
    w = w_all[keep]
    order = np.argsort(right, kind="stable")
    left, right, w = left[order], right[order], w[order]
    m = order.size
    dp = np.zeros(m, dtype=np.float64)
    par = np.full(m, -1, dtype=np.int64)
    prefix = np.zeros(m + 1, dtype=np.float64)
    prefarg = np.full(m + 1, -1, dtype=np.int64)
    maxov, ovp = P.MAXOV, P.OVPEN
    lf, rt, wt = left.tolist(), right.tolist(), w.tolist()
    j0a = np.searchsorted(right, left, side="left")
    j1a = np.searchsorted(right, left + (maxov - 1), side="right")
    for i in range(m):
        li = lf[i]
        j0 = int(j0a[i])
        best = prefix[j0]
        barg = prefarg[j0]
        if j0 < i:
            j1 = min(int(j1a[i]), i)
            for j in range(j0, j1):
                v = dp[j] - ovp * (rt[j] - li + 1)
                if v > best:
                    best = v
                    barg = j
        dp[i] = wt[i] + best
        if dp[i] > prefix[i]:
            prefix[i + 1] = dp[i]
            prefarg[i + 1] = i
        else:
            prefix[i + 1] = prefix[i]
            prefarg[i + 1] = prefarg[i]
        par[i] = barg
    cur = int(prefarg[m])
    out = []
    while cur >= 0:
        out.append(cur)
        cur = int(par[cur])
    return keep[order[np.array(out[::-1], dtype=np.int64)]]


def fill_gaps(ct, cand, sel):
    """Add genes in stretches the chain left empty.

    Prokaryotic and especially viral genomes are gene-dense, so a long
    stretch with no called gene is itself evidence: the best ORF that fits
    there is accepted on a much weaker score.
    """
    if P.FILL_T <= -1e8:
        return sel
    n = ct.n
    cov = np.zeros(n + 2, dtype=bool)
    chosen = list(sel)
    for i in chosen:
        cov[int(cand["left"][i]) - 1:int(cand["right"][i])] = True
    left = cand["left"]
    right = cand["right"]
    score = cand["score"]
    pool = np.flatnonzero((score > P.FILL_T)
                          & ((right - left + 1) >= P.FILL_MINLEN))
    if pool.size == 0:
        return sel
    pool = pool[np.argsort(-score[pool], kind="stable")]
    taken = set(chosen)
    cs = np.zeros(n + 1, dtype=np.int32)
    dirty = True
    for i in pool:
        if i in taken:
            continue
        a, b = int(left[i]) - 1, int(right[i])
        if dirty:
            np.cumsum(cov[:n], out=cs[1:])
            dirty = False
        ov = int(cs[b] - cs[a])
        ln = b - a
        if ov > P.MAXOV or ov > 0.35 * ln:
            continue
        free = ln - ov
        if free < P.FILL_MINLEN:
            continue
        # the empty stretch around this candidate
        lo = a
        while lo > 0 and not cov[lo - 1]:
            lo -= 1
        hi = b
        while hi < n and not cov[hi]:
            hi += 1
        gap = hi - lo
        if free < P.FILL_FRAC * gap:
            continue
        cov[a:b] = True
        taken.add(i)
        chosen.append(i)
        dirty = True
    return np.array(sorted(taken), dtype=np.int64)


def predict(contigs, model, stopmask, fill=False):
    res = []
    for ct in contigs:
        cand = contig_candidates(ct, model, stopmask)
        if cand is None:
            res.append(None)
            continue
        sel = select_genes(cand)
        if fill:
            sel = fill_gaps(ct, cand, sel)
        res.append((cand, sel))
    return res


def genes_for_training(contigs, res):
    """Chosen candidates as coding spans, start positions and components."""
    regions, starts = [], []
    for ci, r in enumerate(res):
        if r is None:
            continue
        cand, sel = r
        ct = contigs[ci]
        for i in sel:
            s = int(cand["strand"][i])
            left = int(cand["left"][i])
            right = int(cand["right"][i])
            if s == 0:
                p0, p1 = left - 1, right - 1
            else:
                p0, p1 = ct.n - right, ct.n - left
            f = p0 % 3
            kb = (p0 - f) // 3
            ke = (p1 - 2 - f) // 3
            if ke - kb < 10:
                continue
            regions.append((int(cand["comp"][i]), ci, s, f, kb, ke))
            starts.append((ci, s, p0, 1 if p0 < 3 else 0))
    return regions, starts


# ----------------------------------------------------------------- mixture
def gene_codon_matrix(contigs, regions):
    """Per-gene codon count vectors."""
    X = np.zeros((len(regions), NCOD), dtype=np.float32)
    pos = {}
    for i, rec in enumerate(regions):
        pos.setdefault((rec[1], rec[2]), []).append(i)
    for (ci, s), ids in pos.items():
        cod = contigs[ci].cod(s)
        for i in ids:
            rec = regions[i]
            f, kb, ke = rec[3], rec[4], rec[5]
            idx = np.arange(f + 3 * kb, f + 3 * ke, 3, dtype=np.int64)
            idx = idx[idx < cod.size]
            v = cod[idx]
            v = v[v >= 0]
            if v.size:
                X[i] = np.bincount(v, minlength=NCOD)
    return X


def kmeans_labels(X, k, seed=12345, iters=12):
    """Hellinger k-means over per-gene codon frequencies."""
    n = X.shape[0]
    tot = X.sum(1, keepdims=True)
    V = np.sqrt(X / np.maximum(tot, 1.0))
    w = tot[:, 0]
    rng = np.random.default_rng(seed)
    cent = np.empty((k, V.shape[1]), dtype=np.float64)
    first = int(np.argmax(w))
    cent[0] = V[first]
    d2 = ((V - cent[0]) ** 2).sum(1)
    for j in range(1, k):
        p = d2 * w
        tt = p.sum()
        if tt <= 0:
            cent[j] = V[rng.integers(n)]
        else:
            cent[j] = V[int(rng.choice(n, p=p / tt))]
        d2 = np.minimum(d2, ((V - cent[j]) ** 2).sum(1))
    lab = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        D = ((V[:, None, :] - cent[None, :, :]) ** 2).sum(2)
        new = np.argmin(D, axis=1).astype(np.int32)
        if np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.sum() >= 3:
                cent[j] = (V[m] * w[m, None]).sum(0) / w[m].sum()
    return lab


def mixture_from_regions(contigs, regions, c3b, c6b, k, bgnt, starts):
    """Cluster the predicted genes by codon usage and fit one model each."""
    nm = Model()
    k = max(1, min(k, len(regions) // 18))
    if k > 1:
        X = gene_codon_matrix(contigs, regions)
        lab = kmeans_labels(X, k)
    else:
        lab = np.zeros(len(regions), dtype=np.int32)
    comps = []
    for j in range(int(lab.max()) + 1 if len(regions) else 1):
        sub = [regions[i] for i in np.flatnonzero(lab == j)]
        if not sub:
            continue
        comps.append(count_regions(contigs, sub))
    if not comps:
        comps = [count_regions(contigs, regions)]
    nm.set_mixture(comps, c3b, c6b)
    nm.stype, nm.pwm = train_start_model(contigs, starts, bgnt)
    nm.ngene = len(regions)
    return nm


def refit_mixture(contigs, regions, c3b, c6b, nk, bgnt, starts):
    """Re-fit the mixture using the component each gene was scored with."""
    nm = Model()
    comps = []
    for j in range(nk):
        sub = [r for r in regions if r[0] == j]
        if len(sub) < 3:
            continue
        comps.append(count_regions(contigs, sub))
    if not comps:
        comps = [count_regions(contigs, regions)]
    nm.set_mixture(comps, c3b, c6b)
    nm.stype, nm.pwm = train_start_model(contigs, starts, bgnt)
    nm.ngene = len(regions)
    return nm


def nt_background(contigs):
    cnt = np.zeros(4, dtype=np.float64)
    for ct in contigs:
        e = ct.seq[0]
        b = e[e < 4]
        if b.size:
            cnt += np.bincount(b, minlength=4)
    tot = cnt.sum()
    if tot == 0:
        return np.full(4, 0.25)
    p = cnt / tot
    p = 0.5 * (p + p[::-1])
    return (p + 0.01) / (p + 0.01).sum()


# ------------------------------------------------------------------ driver
def choose_k(contigs):
    total = sum(ct.n for ct in contigs)
    if total < 20000:
        return 1
    return max(1, int(P.KMIX))


def run(fasta, out_path, threads=1):
    names, seqs = read_fasta(fasta)
    contigs = [Contig(nm, sq) for nm, sq in zip(names, seqs)]
    del seqs
    total = sum(ct.n for ct in contigs)
    log("read %d contigs, %d bp" % (len(contigs), total))
    if total <= P.SMALL_MAX and len(contigs) <= 30:
        # virus-like input: small, one or few replicons, very gene-dense
        P.FILL_MINLEN = min(P.FILL_MINLEN, 120)
        P.FILL_FRAC = min(P.FILL_FRAC, 0.30)
        P.FILL_T = min(P.FILL_T, -30.0)
        P.SQPEN = min(P.SQPEN, 0.3)
        log("virus-sized input: dense gap filling, weak length prior")
    bgnt = nt_background(contigs)
    c3b, c6b = background_counts(contigs)

    stops = detect_stops(contigs, c3b, c6b)
    log("stop codons: %s" % (stops,))
    stopmask = make_stopmask(stops)

    model = bootstrap_model(contigs, stopmask, c3b, c6b)
    if model is None:
        model = Model()
    log("bootstrap: %d ORFs, mean coding %.3f" % (model.ngene, model.mean_coding))

    k = choose_k(contigs)
    res = predict(contigs, model, stopmask)
    for it in range(P.ITERS):
        regions, starts = genes_for_training(contigs, res)
        log("iteration %d: %d genes (K=%d)" % (it, len(regions), model.k))
        if len(regions) < 25:
            break
        if it == 0:
            model = mixture_from_regions(contigs, regions, c3b, c6b, k, bgnt, starts)
        else:
            model = refit_mixture(contigs, regions, c3b, c6b, model.k, bgnt, starts)
        res = predict(contigs, model, stopmask, fill=(it == P.ITERS - 1))
    write_gff(out_path, contigs, res)
    log("done")


def write_gff(path, contigs, res):
    nout = 0
    with open(path, "w") as fh:
        fh.write("##gff-version 3\n")
        for ci, r in enumerate(res):
            if r is None:
                continue
            ct = contigs[ci]
            cand, sel = r
            left = cand["left"][sel]
            right = cand["right"][sel]
            strand = cand["strand"][sel]
            score = cand["score"][sel]
            emit = cand["emit"][sel]
            buf = []
            for k in np.argsort(left, kind="stable"):
                if not emit[k]:
                    continue
                nout += 1
                buf.append("%s\torfsleuth\tCDS\t%d\t%d\t%.1f\t%s\t0\tID=%s_%d\n"
                           % (ct.name, int(left[k]), int(right[k]), float(score[k]),
                              "+" if strand[k] == 0 else "-", ct.name, nout))
            fh.write("".join(buf))
    log("wrote %d CDS rows" % nout)


def fallback(fasta, out_path):
    """Last-resort caller: plain long ORFs under the standard code.

    Used only when the main path raises or produces nothing, so that an
    item always yields a parsable, valid GFF3.
    """
    names, seqs = read_fasta(fasta)
    stopmask = make_stopmask([TAA, TAG, TGA])
    nout = 0
    with open(out_path, "w") as fh:
        fh.write("##gff-version 3\n")
        for nm, raw in zip(names, seqs):
            ct = Contig(nm, raw)
            cands = []
            for s in (0, 1):
                cod = ct.cod(s)
                for f in (0, 1, 2):
                    ncod = (cod.size - f + 2) // 3 if cod.size > f else 0
                    if ncod <= 0:
                        continue
                    cf = cod[f + 3 * np.arange(ncod, dtype=np.int64)]
                    stops = frame_stops(cf, stopmask)
                    if stops.size < 2:
                        continue
                    kb = stops[:-1] + 1
                    ke = stops[1:]
                    ln = (ke - kb + 1) * 3
                    keep = ln >= 150
                    for b, e in zip(kb[keep], ke[keep]):
                        sk = b
                        w = np.flatnonzero((cf[b:e] == ATG) | (cf[b:e] == GTG)
                                           | (cf[b:e] == TTG))
                        if w.size:
                            sk = b + int(w[0])
                        if (e - sk + 1) * 3 < 150:
                            continue
                        p0, p1 = f + 3 * sk, f + 3 * int(e) + 2
                        if s == 0:
                            left, right = p0 + 1, p1 + 1
                        else:
                            left, right = ct.n - p1, ct.n - p0
                        cands.append((p1 - p0, left, right, s))
            cands.sort(reverse=True)
            occ = np.zeros(ct.n + 1, dtype=bool)
            rows = []
            for _, left, right, s in cands:
                if int(occ[left - 1:right].sum()) > 30:
                    continue
                occ[left - 1:right] = True
                rows.append((left, right, s))
            for left, right, s in sorted(rows):
                nout += 1
                fh.write("%s\torfsleuth\tCDS\t%d\t%d\t0.0\t%s\t0\tID=f_%d\n"
                         % (ct.name, left, right, "+" if s == 0 else "-", nout))
            ct.free()
    log("fallback wrote %d CDS rows" % nout)


def has_rows(path):
    try:
        with open(path) as fh:
            for line in fh:
                if not line.startswith("#") and "\tCDS\t" in line:
                    return True
    except OSError:
        return False
    return False


def main(argv):
    if len(argv) < 3:
        sys.stderr.write("usage: genecaller.py <genome.fna> <out.gff3> [threads]\n")
        return 2
    try:
        run(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 1)
    except Exception as err:          # never leave an item without output
        sys.stderr.write("orfsleuth: main path failed (%r), using fallback\n" % (err,))
        try:
            fallback(argv[1], argv[2])
        except Exception as err2:
            sys.stderr.write("orfsleuth: fallback failed too (%r)\n" % (err2,))
            return 1
        return 0
    if not has_rows(argv[2]):
        sys.stderr.write("orfsleuth: no genes called, using fallback\n")
        try:
            fallback(argv[1], argv[2])
        except Exception as err2:
            sys.stderr.write("orfsleuth: fallback failed (%r)\n" % (err2,))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
