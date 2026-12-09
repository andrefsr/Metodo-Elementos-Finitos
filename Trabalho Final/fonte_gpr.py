"""
fonte_gpr.py
------------
Antena Tx (fonte Ricker) e Rx (receptor pontual) para o DGTD 2D - modo TM (Ez, Hx, Hy).

Convencao (mesma do seu Maxwell2D.py: unidades normalizadas, c = 1, tempo = c*t em metros):

        eps_r dEz/dt = (rot H)_z - Jz        (aplique os materiais ANTES de criar a fonte)

Jz(x,y,t) = amp * ricker(t) * g(x,y), com g uma gaussiana de integral 1  ->  Jz e uma
"corrente de linha" (fio infinito em z) de forma de onda ricker(t). Isso e o analogo 2D do
dipolo de Hertz usado em simuladores de GPR (ex.: gprMax).

Frequencia: se voce pensa em Hz, use fc = fc_Hz / c0  (resulta em 1/m, pois c = 1).
"""
import numpy as np
import operators2D as op2D


def ricker(t, fc, t0=None):
    """Wavelet de Ricker (-2a derivada da gaussiana), com pico de espectro em fc.
    t0 = atraso para o pulso comecar ~0 em t = 0 (padrao 1.5/fc  ->  |w(0)| ~ 1e-8)."""
    if t0 is None:
        t0 = 1.5 / fc
    u = (np.pi * fc * (t - t0)) ** 2
    return (1.0 - 2.0 * u) * np.exp(-u)


def _vertices_locais(malha):
    r, s = malha.r, malha.s
    return (int(np.argmin(np.abs(s + r + 2.0))),   # vertice 1: (r,s) = (-1,-1)
            int(np.argmin(np.abs(r - 1.0))),       # vertice 2: (r,s) = ( 1,-1)
            int(np.argmin(np.abs(s - 1.0))))       # vertice 3: (r,s) = (-1, 1)


def localiza(malha, xp, yp, tol=1e-9):
    """Acha o elemento k que contem (xp,yp) e as coordenadas de referencia (r,s) do ponto."""
    va, vb, vc = _vertices_locais(malha)
    xa, ya = malha.x[va], malha.y[va]
    xb, yb = malha.x[vb], malha.y[vb]
    xc, yc = malha.x[vc], malha.y[vc]
    det = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
    lb = ((xp - xa) * (yc - ya) - (xc - xa) * (yp - ya)) / det     # coord. baricentricas
    lc = ((xb - xa) * (yp - ya) - (xp - xa) * (yb - ya)) / det
    la = 1.0 - lb - lc
    k = int(np.argmax(np.minimum(np.minimum(la, lb), lc)))
    if min(la[k], lb[k], lc[k]) < -tol:
        raise ValueError(f"Ponto ({xp}, {yp}) fora da malha.")
    return k, 2.0 * lb[k] - 1.0, 2.0 * lc[k] - 1.0


class FonteRicker:
    """Tx: corrente Jz = amp * ricker(t) * g(x,y), somada ao RHS de Ez (fonte 'soft')."""

    def __init__(self, malha, xs, ys, fc, sigma_s=None, amp=1.0, t0=None, eps_r=None):
        k0, _, _ = localiza(malha, xs, ys)
        area = 2.0 * malha.J[0, k0]                         # area do elemento que contem a fonte
        self.h_loc = np.sqrt(4.0 * area / np.sqrt(3.0))     # aresta do triangulo equilatero equivalente
        self.sigma_s = 0.5 * self.h_loc if sigma_s is None else sigma_s
        self.fc, self.amp = fc, amp
        self.t0 = 1.5 / fc if t0 is None else t0

        g = np.exp(-((malha.x - xs) ** 2 + (malha.y - ys) ** 2) / (2.0 * self.sigma_s ** 2))
        # normaliza para  integral(g dA) = 1  usando a propria matriz de massa do DG
        integral = np.sum(malha.J[0, :] * (malha.MassMatrix @ g).sum(axis=0))
        g = g / integral
        self.k = np.where(g.max(axis=0) > 1e-10 * g.max())[0]      # so os elementos onde g != 0
        gk = g[:, self.k]
        if eps_r is None:                                           # usa o eps_r da malha (aplica_materiais),
            eps_r = getattr(malha, "eps_r", None)                   # se ja tiver sido aplicado
        if eps_r is not None:                                       # eps_r Ez_t = ... - Jz   =>   Ez_t = ... - Jz/eps_r
            gk = gk / eps_r[:, self.k]
        self.gk = gk

    def forma_de_onda(self, t):
        return self.amp * ricker(t, self.fc, self.t0)

    def aplica(self, rhsEz, t):
        """rhsEz  <-  rhsEz - Jz(t)/eps   (in-place)"""
        rhsEz[:, self.k] -= self.forma_de_onda(t) * self.gk


class Receptor:
    """Rx: grava Ez(t) num ponto arbitrario (interpolacao polinomial exata do DG)."""

    def __init__(self, malha, xr, yr, nome=""):
        self.nome, self.xr, self.yr = nome, xr, yr
        self.k, r, s = localiza(malha, xr, yr)
        V = op2D.Vandermonde2D(malha.N, np.array([r]), np.array([s]))
        self.row = (V @ malha.invV)[0]                              # (Np,) : u(r,s) = row @ u_nodal
        self.t, self.Ez = [], []

    def grava(self, t, Ez):
        self.t.append(t)
        self.Ez.append(float(self.row @ Ez[:, self.k]))

    def serie(self):
        return np.array(self.t), np.array(self.Ez)
