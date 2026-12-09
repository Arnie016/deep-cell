"""Radical-pair compass: singlet yield of [FAD.- TrpH.+] versus the direction of a weak magnetic field.

Model (the standard one in the literature, e.g. Hiscock et al. PNAS 2016; Lee et al. J R Soc Interface 2014):
  H = gamma * B.(S1 + S2) + gamma * sum_j S1.A_j.I_j (FAD nuclei) + gamma * sum_j S2.A_j.I_j (Trp nuclei)
  pair born in the singlet state, recombines with one rate k = 1/tau from singlet and triplet alike
  Phi_S = (1/M) sum_mn |<m|P_S|n>|^2 k^2 / (k^2 + (w_m - w_n)^2)
Left out on purpose: exchange and dipolar coupling between the electrons, nuclear Zeeman, the other ~18 nuclei.

Run:  python radical_pair.py test     -> checks against known results
      python radical_pair.py build    -> data/yield.json
"""
import json, sys, time
import numpy as np

GAMMA = 176.085963          # electron gyromagnetic ratio, rad / (microsecond * mT)

# Hyperfine tensors in mT, flavin molecular frame (z = normal to the flavin ring).
# Values as tabulated in Smith, Chowdhury, Peasgood, Dawkins, Kattnig, arXiv:2206.07355 (Tables I, II);
# the N5 / N10 principal values match Hiscock et al., PNAS 113, 4634 (2016).
HFC = {
    'FAD': {
        'N5':  (1.0, [[-0.0995, 0.0029, 0], [0.0029, -0.0875, 0], [0, 0, 1.7569]]),
        'N10': (1.0, [[-0.0149, 0.0021, 0], [0.0021, -0.0237, 0], [0, 0, 0.6046]]),
    },
    'Trp': {
        'N1': (1.0, [[-0.0337, 0.0924, -0.1353], [0.0924, 0.3303, -0.5318], [-0.1353, -0.5318, 0.6679]]),
        'H1': (0.5, [[-0.9921, -0.2091, -0.2003], [-0.2091, -0.2631, 0.2803], [-0.2003, 0.2803, -0.5398]]),
    },
}


def spin_ops(s):
    d = int(round(2 * s + 1)); m = s - np.arange(d)
    sz = np.diag(m).astype(complex)
    sp = np.zeros((d, d), complex)
    for i in range(1, d):
        sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    return [(sp + sp.conj().T) / 2, (sp - sp.conj().T) / 2j, sz]


def embed(op, pos, dims):
    out = np.eye(1, dtype=complex)
    for i, d in enumerate(dims):
        out = np.kron(out, op if i == pos else np.eye(d))
    return out


class Pair:
    def __init__(self, hfc=HFC):
        nuc = [('FAD', *v) for v in hfc['FAD'].values()] + [('Trp', *v) for v in hfc['Trp'].values()]
        dims = [2, 2] + [int(round(2 * s + 1)) for _, s, _ in nuc]
        self.dim = int(np.prod(dims)); self.M = self.dim // 4
        e = spin_ops(0.5)
        self.S1 = [embed(o, 0, dims) for o in e]; self.S2 = [embed(o, 1, dims) for o in e]
        H = np.zeros((self.dim, self.dim), complex)
        for j, (rad, s, A) in enumerate(nuc):
            I = [embed(o, 2 + j, dims) for o in spin_ops(s)]; S = self.S1 if rad == 'FAD' else self.S2
            A = np.asarray(A, float)
            for p in range(3):
                for q in range(3):
                    if A[p, q]: H += GAMMA * A[p, q] * (S[p] @ I[q])
        self.Hhf = H
        self.Sz = [self.S1[i] + self.S2[i] for i in range(3)]
        dot = sum(self.S1[i] @ self.S2[i] for i in range(3))
        self.PS = np.eye(self.dim) / 4 - dot          # singlet projector

    def H(self, B):                                   # B in mT, 3-vector in the molecular frame
        return self.Hhf + GAMMA * sum(B[i] * self.Sz[i] for i in range(3))

    def yields(self, B, ks):
        """Singlet yield for each recombination rate in ks (per microsecond)."""
        w, V = np.linalg.eigh(self.H(B))
        W = np.abs(V.conj().T @ self.PS @ V) ** 2
        d2 = (w[:, None] - w[None, :]) ** 2
        return np.array([(W * (k * k / (k * k + d2))).sum() / self.M for k in ks])


def unit(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def test():
    ok = True
    def check(name, got, want, tol):
        nonlocal ok; good = abs(got - want) <= tol; ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {name}: {got:.5f} (expected {want:.5f} +- {tol})")
    print('1. One-proton radical pair, isotropic 1 mT coupling, long-lived (textbook limits, Timmel et al. 1998)')
    toy = Pair({'FAD': {'H': (0.5, np.eye(3).tolist())}, 'Trp': {}})
    k = [1e-4]
    check('zero field', toy.yields([0, 0, 0], k)[0], 5 / 8, 1e-3)
    check('weak field, 5 uT', toy.yields([0, 0, 0.005], k)[0], 3 / 8, 1e-3)
    check('strong field, 1 T', toy.yields([0, 0, 1000.0], k)[0], 1 / 2, 1e-3)
    print('2. Full pair: polarity blindness, Phi(B) == Phi(-B)')
    p = Pair(); rng = np.random.default_rng(1); worst = 0
    for _ in range(6):
        b = rng.normal(size=3); b *= 0.05 / np.linalg.norm(b)
        worst = max(worst, abs(p.yields(b, [1.0])[0] - p.yields(-b, [1.0])[0]))
    check('largest difference over 6 random directions', worst, 0, 1e-10)
    print('3. Full pair: formula versus brute-force time integration (50 uT, tau = 1 us)')
    from scipy.linalg import expm
    b = 0.05 * unit(0.7, 1.1); dt = 0.002; U = expm(-1j * p.H(b) * dt)
    rho = p.PS / p.M; acc = 0.0; kk = 1.0; n = int(14 / dt)
    for i in range(n):
        t = i * dt; f0 = kk * np.exp(-kk * t) * np.trace(p.PS @ rho).real
        rho = U @ rho @ U.conj().T
        f1 = kk * np.exp(-kk * (t + dt)) * np.trace(p.PS @ rho).real
        acc += (f0 + f1) * dt / 2
    check('time-domain integral', acc, p.yields(b, [kk])[0], 2e-4)
    print('4. Bounds'); y = p.yields(b, [0.1, 1, 10]); check('min yield >= 1/4', float(min(y.min(), 0.25)), 0.25, 0)
    print('ALL PASS' if ok else 'SOME FAILED'); return ok


B_UT = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 100, 150]
TAU = [0.1, 0.2, 0.5, 1, 2, 5, 10]          # microseconds
NT, NP = 33, 48                             # theta in [0, 90 deg], phi in [0, 360)


def build(out):
    p = Pair(); ks = [1 / t for t in TAU]; t0 = time.time()
    th = np.linspace(0, np.pi / 2, NT); ph = np.arange(NP) * 2 * np.pi / NP
    full = np.zeros((len(B_UT), len(TAU), NT, NP))
    for ib, b in enumerate(B_UT):
        for it, t in enumerate(th):
            for ip, f in enumerate(ph):
                if b == 0 and (it or ip): full[ib, :, it, ip] = full[ib, :, 0, 0]; continue
                if it == 0 and ip: full[ib, :, it, ip] = full[ib, :, 0, 0]; continue
                full[ib, :, it, ip] = p.yields(b * 1e-3 * unit(t, f), ks)
        print(f'  B = {b:>3} uT done, {time.time() - t0:.0f} s', flush=True)
    ring = full.mean(axis=3)                               # averaged about the flavin normal
    i50, i1 = B_UT.index(50), TAU.index(1)
    m = full[i50, i1]
    print(f'50 uT, 1 us: yield {m.min():.4f} .. {m.max():.4f}, anisotropy {m.max() - m.min():.4f}; '
          f'ring-averaged {ring[i50, i1].min():.4f} .. {ring[i50, i1].max():.4f}')
    r = lambda a: np.round(a, 5).tolist()
    json.dump({'B_uT': B_UT, 'tau_us': TAU, 'nTheta': NT, 'nPhi': NP,
               'note': 'singlet yield; theta = angle between field and flavin normal, 0..90 deg (mirror for the rest: Phi(B) = Phi(-B))',
               'ring': r(ring), 'mapB': r(full[:, i1]), 'mapTau': r(full[i50])}, open(out, 'w'), separators=(',', ':'))
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1:] == ['test']: sys.exit(0 if test() else 1)
    build(sys.argv[2] if len(sys.argv) > 2 else 'data/yield.json')
