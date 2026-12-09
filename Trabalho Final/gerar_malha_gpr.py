#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gerar_malha_gpr.py
------------------
Gera uma malha triangular 2D (Gmsh MSH v2.2 ASCII, 1a ordem) para um problema de GPR:

        ar (y > Y_INT)  +  solo homogeneo (y < Y_INT)  +  cilindro enterrado

dentro de um dominio quadrado [-LT, LT]^2 (regiao fisica + camada PML).

Depende apenas de numpy + scipy (matplotlib so para a previa .png).
O arquivo de saida e lido por MeshReader2D (mesh_reader.py) sem nenhuma alteracao.

Metodo: DistMesh (Persson & Strang) com nos fixos sobre todas as arestas de restricao
(contorno externo, interface ar/solo e circulo), seguido de verificacao de que cada
aresta de restricao existe na triangulacao (senao, divide a aresta e repete).

Dois modos de cilindro:
  "preenchido" : o cilindro tambem e malhado (physical surface 3) -> voce atribui eps_r/sigma a ele
  "furo_pec"   : o cilindro e um furo; o circulo vira contorno (physical curve 11) e o seu
                 solver atual ja o trata como PEC (toda face sem vizinho entra em mapB)

Alem desses dois, o modo furo_pec grava cilindro_enterrado_fundo.msh: a MESMA malha externa, com o furo
preenchido por solo, para obter o A-scan de fundo (sem alvo) sem diferencas de discretizacao entre malhas.

Physical groups (tags):
  superficies : 1 = Ar, 2 = Solo, 3 = Cilindro
  curvas      : 10 = Contorno_Externo, 11 = Contorno_Cilindro (so no modo furo_pec)
"""
import os
import numpy as np
from scipy.spatial import Delaunay

# =============================== PARAMETROS (metros) ===============================
LT         = 1.0       # semi-lado do dominio total (fisico + PML): [-LT, LT]^2
L_FIS      = 0.5       # fim da regiao fisica / inicio da PML (= L em sigmas() do Maxwell2D.py)
Y_INT      = -0.15     # interface ar/solo (y > Y_INT e ar). None -> dominio inteiro e solo
XC, YC     = 0.0, -0.30  # centro do cilindro
RAIO       = 0.07      # raio do cilindro
EPS_R_SOLO = 6.0       # usado SO para dimensionar a malha (lambda_solo = lambda_ar/sqrt(eps_r))
H_AR       = 0.15      # tamanho de elemento no ar
H_CIL      = 0.022     # tamanho de elemento junto ao cilindro
N_CIRC_MIN = 20        # no minimo este numero de segmentos no circulo
GRAD       = 0.25      # gradacao: quanto h cresce por metro de distancia da interface/cilindro
FATOR_PML  = 1.5       # elementos ate 1.5x maiores no fundo da PML (use 1.0 para desligar)
SEED       = 0

H_SOLO = H_AR / np.sqrt(EPS_R_SOLO)

TAG_AR, TAG_SOLO, TAG_CIL = 1, 2, 3
TAG_EXT, TAG_CIL_PEC = 10, 11


# ================================ FUNCAO DE TAMANHO ================================
def tamanho(p):
    """Tamanho alvo de aresta h(x,y)."""
    x, y = p[:, 0], p[:, 1]
    if Y_INT is None:
        h_mat = np.full(len(p), H_SOLO)
    else:
        h_int = min(H_AR, H_SOLO)
        h_ar_local = np.minimum(H_AR, h_int + GRAD * np.abs(y - Y_INT))
        h_mat = np.where(y > Y_INT, h_ar_local, H_SOLO)
    d_cil = np.abs(np.hypot(x - XC, y - YC) - RAIO)
    h = np.minimum(h_mat, H_CIL + GRAD * d_cil)
    d_pml = np.maximum(np.maximum(np.abs(x) - L_FIS, np.abs(y) - L_FIS), 0.0)
    return h * (1.0 + (FATOR_PML - 1.0) * np.clip(d_pml / 0.15, 0.0, 1.0))


# ================================== GEOMETRIA (PSLG) ================================
def discretiza_segmento(a, b, nsub=400):
    """Pontos de a ate b espacados segundo h(x,y) (inclui os dois extremos)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.0, 1.0, nsub + 1)
    pts = a + t[:, None] * (b - a)
    h = tamanho(pts)
    ds = np.linalg.norm(b - a) / nsub
    integ = np.concatenate([[0.0], np.cumsum(ds * 0.5 * (1.0 / h[1:] + 1.0 / h[:-1]))])
    n = max(1, int(round(integ[-1])))
    tt = np.interp(np.linspace(0.0, integ[-1], n + 1), integ, t)
    return a + tt[:, None] * (b - a)


class PSLG:
    """Acumula nos fixos e segmentos de restricao, sem duplicar vertices."""
    def __init__(self):
        self.pts, self.segs, self._idx = [], [], {}

    def _id(self, p):
        k = (round(p[0], 12), round(p[1], 12))
        if k not in self._idx:
            self._idx[k] = len(self.pts)
            self.pts.append(np.array(p, float))
        return self._idx[k]

    def polilinha(self, pontos, fechada=False):
        ids = [self._id(p) for p in pontos]
        for i in range(len(ids) - 1):
            self.segs.append((ids[i], ids[i + 1]))
        if fechada:
            self.segs.append((ids[-1], ids[0]))


def monta_geometria():
    g = PSLG()
    y0 = Y_INT
    if y0 is None:
        cantos = [(-LT, -LT), (LT, -LT), (LT, LT), (-LT, LT)]
        for i in range(4):
            g.polilinha(discretiza_segmento(cantos[i], cantos[(i + 1) % 4]))
    else:
        g.polilinha(discretiza_segmento((-LT, -LT), (LT, -LT)))   # base
        g.polilinha(discretiza_segmento((LT, -LT), (LT, y0)))     # direita (solo)
        g.polilinha(discretiza_segmento((LT, y0), (LT, LT)))      # direita (ar)
        g.polilinha(discretiza_segmento((LT, LT), (-LT, LT)))     # topo
        g.polilinha(discretiza_segmento((-LT, LT), (-LT, y0)))    # esquerda (ar)
        g.polilinha(discretiza_segmento((-LT, y0), (-LT, -LT)))   # esquerda (solo)
        g.polilinha(discretiza_segmento((-LT, y0), (LT, y0)))     # interface ar/solo
    n_circ = max(N_CIRC_MIN, int(round(2 * np.pi * RAIO / H_CIL)))
    th = 2 * np.pi * np.arange(n_circ) / n_circ
    circ = np.column_stack([XC + RAIO * np.cos(th), YC + RAIO * np.sin(th)])
    n_antes = len(g.segs)
    g.polilinha(circ, fechada=True)
    eh_circulo = [False] * n_antes + [True] * n_circ
    return np.array(g.pts), list(g.segs), eh_circulo


# =================================== DISTMESH ======================================
def rede_inicial(rng, furo):
    h0 = H_CIL
    xs = np.arange(-LT, LT + h0, h0)
    ys = np.arange(-LT, LT + h0, h0 * np.sqrt(3) / 2)
    X, Y = np.meshgrid(xs, ys)
    X[1::2] += h0 / 2
    p = np.column_stack([X.ravel(), Y.ravel()])
    h = tamanho(p)
    ok = (np.abs(p[:, 0]) < LT - 0.5 * h) & (np.abs(p[:, 1]) < LT - 0.5 * h)
    p, h = p[ok], h[ok]
    r0 = 1.0 / h**2
    keep = rng.random(len(p)) < r0 / r0.max()
    p = p[keep]
    if furo:
        p = p[np.hypot(p[:, 0] - XC, p[:, 1] - YC) > RAIO + 0.5 * tamanho(p)]
    return p


def suavizar(pfix, pfree, furo, niter, dptol=1e-3, Fscale=1.2, deltat=0.2):
    nfix = len(pfix)
    for _ in range(niter):
        p = np.vstack([pfix, pfree])
        tri = Delaunay(p).simplices
        if furo:
            c = p[tri].mean(axis=1)
            tri = tri[np.hypot(c[:, 0] - XC, c[:, 1] - YC) > RAIO]
        bars = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
        bv = p[bars[:, 0]] - p[bars[:, 1]]
        L = np.hypot(bv[:, 0], bv[:, 1])
        hb = tamanho(0.5 * (p[bars[:, 0]] + p[bars[:, 1]]))
        L0 = hb * Fscale * np.sqrt((L**2).sum() / (hb**2).sum())
        F = np.maximum(L0 - L, 0.0)
        Fvec = (F / L)[:, None] * bv
        Ftot = np.zeros_like(p)
        np.add.at(Ftot, bars[:, 0], Fvec)
        np.add.at(Ftot, bars[:, 1], -Fvec)
        Ftot[:nfix] = 0.0
        mov = deltat * Ftot[nfix:]
        pfree = pfree + mov
        # mantem os nos livres dentro do quadrado (e fora do furo)
        m = 0.3 * tamanho(pfree)
        pfree[:, 0] = np.clip(pfree[:, 0], -LT + m, LT - m)
        pfree[:, 1] = np.clip(pfree[:, 1], -LT + m, LT - m)
        if furo:
            pfree = pfree[np.hypot(pfree[:, 0] - XC, pfree[:, 1] - YC) > RAIO]
            mov = mov[:len(pfree)]
        if len(mov) and np.max(np.hypot(mov[:, 0], mov[:, 1]) / tamanho(pfree)) < dptol:
            break
    return pfree


def segmentos_faltando(tri, segs, n):
    chaves = set((np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1) @ [n, 1]).tolist())
    return [k for k, (i, j) in enumerate(segs) if min(i, j) * n + max(i, j) not in chaves]


def malhar(furo):
    rng = np.random.default_rng(SEED)
    pfix, segs, eh_circ = monta_geometria()
    pfree = rede_inicial(rng, furo)
    niter = 400
    for rodada in range(20):
        pfree = suavizar(pfix, pfree, furo, niter)
        p = np.vstack([pfix, pfree])
        tri = Delaunay(p).simplices
        falta = segmentos_faltando(tri, segs, len(p) + 1)
        if not falta:
            break
        print(f"   [rodada {rodada}] {len(falta)} aresta(s) de restricao ausente(s): subdividindo")
        novos = []
        for k in sorted(falta, reverse=True):
            i, j = segs[k]
            m = 0.5 * (pfix[i] + pfix[j])
            if eh_circ[k]:
                v = m - np.array([XC, YC])
                m = np.array([XC, YC]) + RAIO * v / np.linalg.norm(v)
            idx = len(pfix) + len(novos)
            novos.append(m)
            segs[k] = (i, idx)
            segs.append((idx, j))
            eh_circ.append(eh_circ[k])
        pfix = np.vstack([pfix, np.array(novos)])
        niter = 40
    else:
        raise RuntimeError("Nao foi possivel recuperar todas as arestas de restricao.")
    return p, tri


# ================================ POS-PROCESSAMENTO ================================
def finaliza(p, tri, furo):
    c = p[tri].mean(axis=1)
    if furo:
        tri = tri[np.hypot(c[:, 0] - XC, c[:, 1] - YC) > RAIO]
    # remove nos nao usados e renumera
    usados = np.unique(tri)
    novo = -np.ones(len(p), int)
    novo[usados] = np.arange(len(usados))
    p, tri = p[usados], novo[tri]
    # orientacao anti-horaria
    a, b, cc = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    area2 = (b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])
    neg = area2 < 0
    tri[neg] = tri[neg][:, [0, 2, 1]]
    # regioes
    c = p[tri].mean(axis=1)
    tags = np.full(len(tri), TAG_SOLO)
    if Y_INT is not None:
        tags[c[:, 1] > Y_INT] = TAG_AR
    tags[np.hypot(c[:, 0] - XC, c[:, 1] - YC) < RAIO] = TAG_CIL
    # arestas de contorno = arestas que pertencem a um unico triangulo
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    ue, cont = np.unique(e, axis=0, return_counts=True)
    bnd = ue[cont == 1]
    mid = 0.5 * (p[bnd[:, 0]] + p[bnd[:, 1]])
    # ponto medio de uma corda do poligono fica DENTRO do circulo (~R*cos(pi/n)), nao sobre ele:
    # a aresta e do cilindro se o ponto medio esta no disco; as do contorno externo estao longe dele
    no_circulo = np.hypot(mid[:, 0] - XC, mid[:, 1] - YC) < RAIO + 1e-9
    tag_lin = np.where(no_circulo, TAG_CIL_PEC, TAG_EXT)
    return p, tri, tags, bnd, tag_lin


def verifica(p, tri, tags, tol=1e-9):
    """Nenhum triangulo pode cruzar a interface ou o circulo (malha conforme com a geometria)."""
    r = np.hypot(p[tri][:, :, 0] - XC, p[tri][:, :, 1] - YC)
    assert not np.any((r.min(1) < RAIO - tol) & (r.max(1) > RAIO + tol)), "triangulo cruza o circulo"
    if Y_INT is not None:
        y = p[tri][:, :, 1]
        assert not np.any((y.min(1) < Y_INT - tol) & (y.max(1) > Y_INT + tol)), "triangulo cruza a interface"


def estatisticas(p, tri, tags, furo):
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    sper = 0.5 * (la + lb + lc)
    inr = area / sper                                     # mesmo "dtscale" do seu setup.py
    ang = lambda x, y, z: np.degrees(np.arccos(np.clip((y**2 + z**2 - x**2) / (2 * y * z), -1, 1)))
    amin = np.minimum(np.minimum(ang(la, lb, lc), ang(lb, lc, la)), ang(lc, la, lb))
    print(f"   nos = {len(p)} | triangulos K = {len(tri)} | "
          f"ar = {np.sum(tags == TAG_AR)}, solo = {np.sum(tags == TAG_SOLO)}, cilindro = {np.sum(tags == TAG_CIL)}")
    esperada = (2 * LT) ** 2 - (np.pi * RAIO**2 if furo else 0.0)   # furo: poligono inscrito => ligeiramente menor
    print(f"   area total = {area.sum():.6f} (esperada ~ {esperada:.6f})")
    print(f"   angulo minimo = {amin.min():.1f} graus (mediano {np.median(amin):.1f}) | "
          f"raio inscrito: min = {inr.min():.4f}, mediano = {np.median(inr):.4f}  <- min(dtscale) define o dt")


def escreve_msh(nome, p, tri, tags, bnd, tag_lin, furo):
    NOMES = {TAG_AR: (2, "Ar"), TAG_SOLO: (2, "Solo"), TAG_CIL: (2, "Cilindro"),
             TAG_EXT: (1, "Contorno_Externo"), TAG_CIL_PEC: (1, "Contorno_Cilindro")}
    nomes = [(NOMES[t][0], t, NOMES[t][1]) for t in sorted(set(tags.tolist()) | set(tag_lin.tolist()))]
    with open(nome, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write(f"$PhysicalNames\n{len(nomes)}\n")
        for d, t, n in nomes:
            f.write(f'{d} {t} "{n}"\n')
        f.write("$EndPhysicalNames\n")
        f.write(f"$Nodes\n{len(p)}\n")
        for i, (x, y) in enumerate(p, 1):
            f.write(f"{i} {x:.16e} {y:.16e} 0\n")
        f.write("$EndNodes\n")
        f.write(f"$Elements\n{len(bnd) + len(tri)}\n")
        k = 1
        for (a, b), t in zip(bnd, tag_lin):
            f.write(f"{k} 1 2 {t} {t} {a + 1} {b + 1}\n"); k += 1
        for (a, b, c), t in zip(tri, tags):
            f.write(f"{k} 2 2 {t} {t} {a + 1} {b + 1} {c + 1}\n"); k += 1
        f.write("$EndElements\n")


def malha_de_fundo(p, tri, tags, bnd, tag_lin):
    """Fundo do A-scan (sem alvo): a MESMA malha do modo furo_pec, com o furo preenchido por um leque
    de triangulos de solo (tag 2). Fora do cilindro os nos/elementos sao identicos aos da malha PEC,
    entao a diferenca (com alvo - fundo) isola o eco sem erro de discretizacao entre malhas."""
    r = np.hypot(p[:, 0] - XC, p[:, 1] - YC)
    idx = np.where(np.abs(r - RAIO) < 1e-9)[0]
    idx = idx[np.argsort(np.arctan2(p[idx, 1] - YC, p[idx, 0] - XC))]          # vertices do circulo, anti-horario
    arestas_circ = {tuple(sorted(e)) for e in bnd[tag_lin == TAG_CIL_PEC].tolist()}
    assert arestas_circ == {tuple(sorted((idx[i], idx[(i + 1) % len(idx)]))) for i in range(len(idx))}, \
        "vertices do circulo nao formam o contorno do furo"
    centro = len(p)
    p2 = np.vstack([p, [XC, YC]])
    leque = np.column_stack([np.full(len(idx), centro), idx, np.roll(idx, -1)])  # (centro, v_i, v_i+1): anti-horario
    tri2 = np.vstack([tri, leque])
    tags2 = np.concatenate([tags, np.full(len(leque), TAG_SOLO)])
    manter = tag_lin == TAG_EXT                                                 # as arestas do circulo agora sao internas
    return p2, tri2, tags2, bnd[manter], tag_lin[manter]


def previa(nome_png, p, tri, tags, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    cores = {TAG_AR: "#dbeafe", TAG_SOLO: "#e7d3b5", TAG_CIL: "#f87171"}
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_collection(PolyCollection(p[tri], facecolors=[cores[t] for t in tags], edgecolors="k", linewidths=0.25))
    ax.plot([-L_FIS, L_FIS, L_FIS, -L_FIS, -L_FIS], [-L_FIS, -L_FIS, L_FIS, L_FIS, -L_FIS], "--", color="g", lw=1.2,
            label="inicio da PML (L = %.2f)" % L_FIS)
    ax.set_xlim(-LT, LT); ax.set_ylim(-LT, LT); ax.set_aspect("equal")
    ax.set_title(titulo); ax.legend(loc="upper right")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(nome_png, dpi=140); plt.close(fig)


def gerar(modo, pasta):
    furo = (modo == "furo_pec")
    print(f"\n== Modo: {modo} ==")
    p, tri = malhar(furo)
    p, tri, tags, bnd, tag_lin = finaliza(p, tri, furo)
    verifica(p, tri, tags)
    estatisticas(p, tri, tags, furo)
    sufixo = "_furo_PEC" if furo else ""
    arq = os.path.join(pasta, f"cilindro_enterrado{sufixo}.msh")
    escreve_msh(arq, p, tri, tags, bnd, tag_lin, furo)
    previa(os.path.join(pasta, f"previa_malha{sufixo}.png"), p, tri, tags,
           f"GPR 2D - cilindro {'(furo PEC)' if furo else 'preenchido'} | K = {len(tri)}")
    print(f"   -> {arq}")
    if furo:
        p2, tri2, tags2, bnd2, tl2 = malha_de_fundo(p, tri, tags, bnd, tag_lin)
        verifica(p2, tri2, tags2)
        arq2 = os.path.join(pasta, "cilindro_enterrado_fundo.msh")
        escreve_msh(arq2, p2, tri2, tags2, bnd2, tl2, False)
        print(f"   -> {arq2}  (fundo: mesma malha externa, furo preenchido com solo; K = {len(tri2)})")


if __name__ == "__main__":
    pasta = os.path.dirname(os.path.abspath(__file__))
    for modo in ("preenchido", "furo_pec"):
        gerar(modo, pasta)
