"""
Projeto 4 - FEM 3D com elementos de Nédélec (tipo 1, mais baixa ordem) em tetraedros.

  P1) Cavidade ressonante retangular (a x b x c) com paredes PEC:
          rot rot E = lambda E  em Omega,   n x E = 0  em dOmega
      (na tabela, "lambda" é o número de onda  k = sqrt(autovalor), em 1/m, como em
       lambda = sqrt((m pi/a)^2 + (n pi/b)^2 + (p pi/c)^2))
  P2) Guia de onda retangular (WR340, TE10, 2,45 GHz) com obstáculo dielétrico 3D:
          rot( (1/mu_r) rot E ) - k0^2 eps_r E = 0
      PEC nas paredes laterais, condição absorvente de 1a ordem nas portas S1 (z = z1) e S2 (z = z2):
          n x rot E + j beta n x (n x E) = -j 2 beta E_inc  (S1)        = 0  (S2)
      e extração de R e T por ortogonalidade modal.

Elemento de Nédélec de mais baixa ordem no tetraedro (uma função por aresta i->j):
      N = lambda_i grad(lambda_j) - lambda_j grad(lambda_i)
  Elemento de referência: vértices (0,0,0), (1,0,0), (0,1,0), (0,0,1); arestas
  (0,1), (0,2), (0,3), (1,2), (1,3), (2,3);  rot N^ = 2 grad(lambda_i) x grad(lambda_j)  (constante).
  Mapeamento  x = x0 + J xi,  J = [x1-x0, x2-x0, x3-x0]  (Piola):
      N = J^{-T} N^,    rot N = (1/det J) J rot^ N^
  Matrizes do elemento a partir do elemento de referência:
      K_ab = int rot N_a . rot N_b dV = (J c_a . J c_b) / (6 |det J|),       c_a = rot^ N^_a
      M_ab = int N_a . N_b dV = |det J| sum_pq G_pq int N^_a,p N^_b,q dxi,    G = (J^T J)^{-1}
  O grau de liberdade de cada aresta é a circulação tangencial (orientação: do menor ao maior índice
  global de nó). As equações das arestas sobre paredes PEC (n x E = 0) são ELIMINADAS do sistema.

Malhas: gerador estruturado próprio (cada hexaedro dividido em 6 tetraedros, triangulação de Kuhn,
conforme) e, opcionalmente, malhas não estruturadas do Gmsh (--gmsh).

Uso:   python fem3d_nedelec.py p1  [--gmsh] [--fine]
       python fem3d_nedelec.py p2  [--gmsh] [--nx N]

Dependências: numpy, scipy, matplotlib  (e gmsh, só com --gmsh)
"""
import sys
import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

C0 = 299792458.0
EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
FACES = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]                 # face i é oposta ao vértice i
G_REF = np.array([[-1.0, -1.0, -1.0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
REFV = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
CURL_REF = np.array([2 * np.cross(G_REF[i], G_REF[j]) for (i, j) in EDGES])   # (6,3)


# ----------------------------------------------------------------------------
# Malhas de tetraedros
# ----------------------------------------------------------------------------
def mesh_box(xs, ys, zs):
    """Grade (possivelmente não uniforme) de hexaedros, cada um dividido em 6 tetraedros (Kuhn)."""
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    I, J, K = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    E = np.eye(3, dtype=int)
    tets = []
    for perm in itertools.permutations(range(3)):
        p = np.stack([I, J, K])
        ids = [idx(*p)]
        for ax in perm:
            p = p + E[ax][:, None]
            ids.append(idx(*p))
        tets.append(np.stack(ids, axis=1))
    return nodes, np.vstack(tets)


def mesh_gmsh(lo, hi, h, obstacle=None):
    """Malha não estruturada do Gmsh (OCC) da caixa [lo,hi]; obstacle = (lo, hi) é fragmentado (conforme)."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("caixa")
    occ = gmsh.model.occ
    box = occ.addBox(*lo, *(np.array(hi) - np.array(lo)))
    if obstacle is not None:
        o = occ.addBox(*obstacle[0], *(np.array(obstacle[1]) - np.array(obstacle[0])))
        occ.fragment([(3, box)], [(3, o)])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 * h)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    etypes, _, enodes = gmsh.model.mesh.getElements(3)
    gmsh.finalize()
    t = np.asarray(enodes[list(etypes).index(4)], dtype=np.int64).reshape(-1, 4)
    used = np.unique(t)
    table = np.zeros((int(max(tags)) + 1, 3))
    table[np.asarray(tags, dtype=np.int64)] = np.asarray(xyz).reshape(-1, 3)
    return table[used], np.searchsorted(used, t)


# ----------------------------------------------------------------------------
# Elemento de referência, mapeamento, arestas
# ----------------------------------------------------------------------------
def ref_basis(xi):
    """Funções de base no elemento de referência: (nq, 6, 3)."""
    lam = np.stack([1 - xi.sum(axis=1), xi[:, 0], xi[:, 1], xi[:, 2]], axis=1)
    return np.stack([lam[:, i, None] * G_REF[j] - lam[:, j, None] * G_REF[i] for (i, j) in EDGES], axis=1)


_A, _B = (5 + 3 * np.sqrt(5)) / 20, (5 - np.sqrt(5)) / 20
QT_PTS = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])     # exata até grau 2
QT_W = np.full(4, 1 / 24)


def quad_tri(n):
    xg, wg = np.polynomial.legendre.leggauss(n)
    xg, wg = 0.5 * (xg + 1), 0.5 * wg
    U, V = np.meshgrid(xg, xg, indexing="ij")
    return np.stack([U.ravel(), (V * (1 - U)).ravel()], axis=1), (np.outer(wg, wg) * (1 - U)).ravel()


def mapping(nodes, tets):
    x0 = nodes[tets[:, 0]]
    J = np.stack([nodes[tets[:, k]] - x0 for k in (1, 2, 3)], axis=2)               # J[e,:,k]
    det = np.linalg.det(J)
    return x0, J, det, np.linalg.inv(J)


def edge_structure(tets, nn):
    nel = len(tets)
    e = np.stack([tets[:, [i, j]] for (i, j) in EDGES], axis=1)                     # (nel,6,2)
    sgn = np.where(e[:, :, 0] < e[:, :, 1], 1.0, -1.0)
    key = np.sort(e, axis=2)
    key = key[:, :, 0].astype(np.int64) * nn + key[:, :, 1]
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    uniq = np.stack([uk // nn, uk % nn], axis=1)                                     # (nE,2)
    return inv.reshape(nel, 6), sgn, uniq


def element_matrices(nodes, tets, sgn):
    x0, J, det, invJ = mapping(nodes, tets)
    ad = np.abs(det)
    Jc = np.einsum("eij,aj->eai", J, CURL_REF)                                        # J c_a
    Ke = np.einsum("eai,ebi->eab", Jc, Jc) / (6 * ad)[:, None, None]
    Nh = ref_basis(QT_PTS)
    Mhat = np.einsum("q,qia,qjb->ijab", QT_W, Nh, Nh)                                 # integrais de referência
    G = np.einsum("eak,ebk->eab", invJ, invJ)                                         # (J^T J)^{-1}
    Me = ad[:, None, None] * np.einsum("eab,ijab->eij", G, Mhat)
    S = sgn[:, :, None] * sgn[:, None, :]
    return Ke * S, Me * S


def to_sparse(Ae, el_edges, nE):
    rows = np.repeat(el_edges, 6, axis=1).ravel()
    cols = np.tile(el_edges, (1, 6)).ravel()
    return sp.coo_matrix((Ae.ravel(), (rows, cols)), shape=(nE, nE)).tocsr()


def wall_edges(nodes, uniq, walls, tol=1e-9):
    """Arestas contidas em algum plano de parede: walls = [(eixo, valor), ...] (ambos os nós no plano)."""
    on = np.zeros(len(uniq), dtype=bool)
    for ax, val in walls:
        on |= (np.abs(nodes[uniq[:, 0], ax] - val) < tol) & (np.abs(nodes[uniq[:, 1], ax] - val) < tol)
    return on


# ----------------------------------------------------------------------------
# P1: cavidade ressonante
# ----------------------------------------------------------------------------
A_C, B_C, C_C = 1.0, 0.6, 0.4


def cavity_modes(nmax=8):
    """Grupos de modos exatos [(lambda=k^2, k, multiplicidade, [rótulos])], ordenados por k."""
    L = []
    for m, n, p in itertools.product(range(nmax + 1), repeat=3):
        if (m > 0) + (n > 0) + (p > 0) < 2:
            continue
        lam = (m * np.pi / A_C) ** 2 + (n * np.pi / B_C) ** 2 + (p * np.pi / C_C) ** 2
        L.append((lam, f"{m}{n}{p}", 2 if (m > 0 and n > 0 and p > 0) else 1))   # 2 polarizações se todos > 0
    L.sort(key=lambda t: (round(t[0], 8), t[1]))
    groups = []
    for lam, lab, mult in L:
        if groups and abs(lam - groups[-1][0]) < 1e-8 * lam:
            groups[-1][2] += mult
            groups[-1][3].append(lab)
        else:
            groups.append([lam, np.sqrt(lam), mult, [lab]])
    return groups


def solve_cavity(nodes, tets, ngroups=8):
    """
    Autovalores FEM de rot rot E = lambda E (arestas das paredes PEC eliminadas).  O núcleo do rotacional
    (lambda = 0, campos gradientes) tem multiplicidade enorme; por isso usa-se shift-and-invert com
    sigma = 1,003 lambda_exato e se pedem apenas tantos autovalores quanto a multiplicidade exata.
    """
    el_edges, sgn, uniq = edge_structure(tets, len(nodes))
    Ke, Me = element_matrices(nodes, tets, sgn)
    nE = len(uniq)
    K, M = to_sparse(Ke, el_edges, nE), to_sparse(Me, el_edges, nE)
    walls = [(0, 0.0), (0, A_C), (1, 0.0), (1, B_C), (2, 0.0), (2, C_C)]
    free = np.where(~wall_edges(nodes, uniq, walls))[0]
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    groups = cavity_modes()[:ngroups]
    out = []
    for lam, k, mult, labs in groups:
        v = spla.eigsh(Kf, k=mult, M=Mf, sigma=1.003 * lam, which="LM", tol=1e-12)[0]
        out.append(np.sort(v))
    return groups, out


def run_p1(use_gmsh=False, fine=False):
    sizes = [0.1, 0.05] + ([0.025] if fine else [])
    results = []
    for h in sizes:
        if use_gmsh:
            nodes, tets = mesh_gmsh((0, 0, 0), (A_C, B_C, C_C), h)
        else:
            nodes, tets = mesh_box(np.linspace(0, A_C, int(round(A_C / h)) + 1),
                                   np.linspace(0, B_C, int(round(B_C / h)) + 1),
                                   np.linspace(0, C_C, int(round(C_C / h)) + 1))
        groups, lam = solve_cavity(nodes, tets)
        results.append((h, len(tets), groups, lam))
    return results


def print_p1(results):
    groups = results[0][2]
    print(f"Cavidade a = {A_C} m, b = {B_C} m, c = {C_C} m (ar, paredes PEC).  Valores em k = sqrt(lambda), 1/m.")
    for h, nt, _, lam in results:
        print(f"\nMalha h = {h} m ({nt} tetraedros):")
        print(f"  {'modo':>8s} {'k analítico':>12s} {'k FEM':>12s} {'erro e = |ka-kh|/|ka|':>24s}")
        for (l, k, mult, labs), v in zip(groups, lam):
            kh = np.sqrt(v)
            for q, kq in enumerate(kh):
                nome = "/".join(labs) + (f" (x{mult})" if mult > 1 else "")
                print(f"  {nome if q == 0 else '':>8s} {k:12.5f} {kq:12.5f} {abs(k - kq) / k:24.3e}")
    print("\nTabela do enunciado (malha mais fina):")
    h, nt, _, lam = results[-1]
    print(f"  {'TMmnp':>6s} {'Analítico (ka)':>15s} {'FEM (kh)':>12s} {'e':>12s}")
    for lab in ("110", "210", "111"):
        for (l, k, mult, labs), v in zip(groups, lam):
            if lab in labs:
                kh = np.sqrt(v)
                print(f"  {lab:>6s} {k:15.5f} " + "  ".join(f"{x:12.5f} {abs(k-x)/k:12.3e}" for x in kh))
    if len(results) > 1:
        print("\nOrdem de convergência de k (sequência h, h/2):")
        for (l, k, mult, labs), v1, v2 in zip(groups, results[0][3], results[1][3]):
            e1, e2 = np.abs(np.sqrt(v1) - k) / k, np.abs(np.sqrt(v2) - k) / k
            print(f"  {'/'.join(labs):>8s}: alpha = {np.log(e1.max() / e2.max()) / np.log(2):.2f}")


# ----------------------------------------------------------------------------
# P2: guia de onda com obstáculo dielétrico
# ----------------------------------------------------------------------------
A_W, B_W = 86.36e-3, 43.18e-3
F_W = 2.45e9
K0 = 2 * np.pi * F_W / C0
BETA = np.sqrt(K0 ** 2 - (np.pi / A_W) ** 2)
LAMG = 2 * np.pi / BETA
EPS_R, MU_R = 4.0, 1.0


def boundary_faces(tets):
    """Faces de contorno (contadas uma vez): nós, tetraedro e índice local da face."""
    nel = len(tets)
    f = np.stack([tets[:, list(F)] for F in FACES], axis=1)                          # (nel,4,3)
    fs = np.sort(f, axis=2).reshape(-1, 3)
    uniq, first, counts = np.unique(fs, axis=0, return_index=True, return_counts=True)
    sel = first[counts == 1]
    return fs[sel], sel // 4, sel % 4


def port_data(nodes, tets, el_edges, sgn, nE, z0, e10=True):
    """
    Matriz P_ab = int_S (N_a)_t . (N_b)_t dS  e vetor o_a = int_S e10(x) (N_a)_y dS sobre a porta z = z0
    (componentes tangenciais x e y; apenas as arestas da face contribuem com traço tangencial).
    """
    fn, te, lf = boundary_faces(tets)
    on = np.all(np.abs(nodes[fn][:, :, 2] - z0) < 1e-9, axis=1)
    te, lf = te[on], lf[on]
    x0, J, det, invJ = mapping(nodes, tets)
    pts, w = quad_tri(4)                                                             # triângulo (soma de pesos = 1/2)
    bary = np.stack([1 - pts.sum(axis=1), pts[:, 0], pts[:, 1]], axis=1)
    P = sp.csr_matrix((nE, nE), dtype=float)
    o = np.zeros(nE)
    for f in range(4):
        e = te[lf == f]
        if len(e) == 0:
            continue
        xi = bary @ REFV[list(FACES[f])]                                              # pontos de Gauss na face (q,3)
        Nh = ref_basis(xi)
        N = np.einsum("eki,qjk->eqji", invJ[e], Nh) * sgn[e][:, None, :, None]       # (e,q,6,3) com sinais globais
        xp = x0[e][:, None, :] + np.einsum("eij,qj->eqi", J[e], xi)
        p = nodes[tets[e]][:, FACES[f], :]                                            # vértices da face
        area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)   # 2 * área
        wq = area2[:, None] * w[None, :]
        Nt = N[..., :2]                                                               # componentes tangenciais
        Pe = np.einsum("eq,eqac,eqbc->eab", wq, Nt, Nt)
        P = P + to_sparse(Pe, el_edges[e], nE)
        sx = np.sin(np.pi * xp[..., 0] / A_W)
        oe = np.einsum("eq,eq,eqa->ea", wq, sx, N[..., 1])
        np.add.at(o, el_edges[e].ravel(), oe.ravel())
    return P, o


def build_guide_mesh(zs, nx, hz=None, use_gmsh=False):
    """Domínio [0,a] x [0,b] x [z1,z2], origem de z no centro do obstáculo; obstáculo apoiado em y = 0."""
    L_obs = LAMG / 2
    z1, z2 = -(L_obs / 2 + zs), L_obs / 2 + zs
    h = A_W / nx
    if use_gmsh:
        nodes, tets = mesh_gmsh((0, 0, z1), (A_W, B_W, z2), h,
                                obstacle=((A_W / 4, 0, -L_obs / 2), (3 * A_W / 4, B_W / 2, L_obs / 2)))
    else:
        hz = hz or h
        n1 = max(1, int(np.ceil(zs / hz)))
        no = max(2, int(np.ceil(L_obs / hz)))
        xs = np.linspace(0, A_W, nx + 1)                       # nx múltiplo de 4: plano x = a/4 e 3a/4 na grade
        ys = np.linspace(0, B_W, nx // 2 + 1)                  # nx/2 par: plano y = b/2 na grade
        zg = np.concatenate([np.linspace(z1, -L_obs / 2, n1 + 1)[:-1], np.linspace(-L_obs / 2, L_obs / 2, no + 1)[:-1],
                             np.linspace(L_obs / 2, z2, n1 + 1)])
        nodes, tets = mesh_box(xs, ys, zg)
    return nodes, tets, z1, z2, L_obs


def solve_guide(zs, nx=8, hz=None, use_gmsh=False, obstacle=True):
    nodes, tets, z1, z2, L_obs = build_guide_mesh(zs, nx, hz, use_gmsh)
    el_edges, sgn, uniq = edge_structure(tets, len(nodes))
    Ke, Me = element_matrices(nodes, tets, sgn)
    cen = nodes[tets].mean(axis=1)
    inside = ((cen[:, 0] > A_W / 4) & (cen[:, 0] < 3 * A_W / 4) & (cen[:, 1] < B_W / 2)
              & (np.abs(cen[:, 2]) < L_obs / 2)) if obstacle else np.zeros(len(tets), bool)
    er = np.where(inside, EPS_R, 1.0)
    mu = np.where(inside, MU_R, 1.0)
    nE = len(uniq)
    K = to_sparse(Ke / mu[:, None, None], el_edges, nE)
    M = to_sparse(Me * er[:, None, None], el_edges, nE)
    P1, o1 = port_data(nodes, tets, el_edges, sgn, nE, z1)
    P2, o2 = port_data(nodes, tets, el_edges, sgn, nE, z2)
    A = (K - K0 ** 2 * M + 1j * BETA * (P1 + P2)).tocsr()
    E0 = 1.0
    b = 1j * 2 * BETA * E0 * np.exp(-1j * BETA * z1) * o1.astype(complex)
    pec = wall_edges(nodes, uniq, [(0, 0.0), (0, A_W), (1, 0.0), (1, B_W)])             # paredes laterais PEC
    free = np.where(~pec)[0]
    u = np.zeros(nE, dtype=complex)
    u[free] = spla.spsolve(A[free][:, free].tocsc(), b[free])
    R = 2 * np.exp(-1j * BETA * z1) / (A_W * B_W * E0) * (o1 @ u) - np.exp(-2j * BETA * z1)
    T = 2 * np.exp(1j * BETA * z2) / (A_W * B_W * E0) * (o2 @ u)
    return dict(R=R, T=T, nel=len(tets), nE=nE, nodes=nodes, tets=tets, el_edges=el_edges, sgn=sgn, u=u,
                z1=z1, z2=z2, L_obs=L_obs)


def run_p2(use_gmsh=False, nx=8):
    print(f"WR340: a = {A_W*1e3:.2f} mm, b = {B_W*1e3:.2f} mm, f = {F_W/1e9:.2f} GHz, beta = {BETA:.4f} rad/m, "
          f"lambda_g = {LAMG*1e3:.2f} mm;  obstáculo: a/2 x b/2 x lambda_g/2, eps_r = {EPS_R:g}, mu_r = {MU_R:g}")
    ref = solve_guide(0.5 * LAMG, nx, use_gmsh=use_gmsh, obstacle=False)
    print(f"Validação (guia vazio, zs = lambda_g/2): |R| = {abs(ref['R']):.2e}, |T| = {abs(ref['T']):.6f}")
    print(f"\n{'zs':>10s} {'#tetra':>8s} {'#arestas':>9s} {'R':>24s} {'|R|':>8s} {'T':>24s} {'|T|':>8s} {'|R|²+|T|²':>11s}")
    out = {}
    for fac, nome in ((0.5, "lambda_g/2"), (1.0, "lambda_g"), (1.5, "3lambda_g/2"), (2.0, "2lambda_g")):
        r = solve_guide(fac * LAMG, nx, use_gmsh=use_gmsh)
        out[nome] = r
        R, T = r["R"], r["T"]
        print(f"{nome:>10s} {r['nel']:8d} {r['nE']:9d} {R.real:+10.5f}{R.imag:+10.5f}j {abs(R):8.5f} "
              f"{T.real:+10.5f}{T.imag:+10.5f}j {abs(T):8.5f} {abs(R)**2 + abs(T)**2:11.6f}")
    return out


def plot_slice(r, fname="campo_guia_fatia.png"):
    """|E| nos centroides dos tetraedros próximos ao plano x = a/2 (vista z-y)."""
    nodes, tets, el_edges, sgn, u = r["nodes"], r["tets"], r["el_edges"], r["sgn"], r["u"]
    x0, J, det, invJ = mapping(nodes, tets)
    cen = np.array([[0.25, 0.25, 0.25]])
    N = np.einsum("eki,qjk->eqji", invJ, ref_basis(cen))[:, 0] * sgn[:, :, None]
    E = np.einsum("ea,eai->ei", u[el_edges], N)
    xc = nodes[tets].mean(axis=1)
    dx = A_W / 8
    sel = np.abs(xc[:, 0] - A_W / 2) < dx
    fig, ax = plt.subplots(figsize=(12, 3.2))
    sc = ax.scatter(xc[sel, 2] * 1e3, xc[sel, 1] * 1e3, c=np.linalg.norm(np.abs(E[sel]), axis=1), s=14, cmap="inferno")
    plt.colorbar(sc, ax=ax, label="|E| (V/m, E0 = 1)")
    L = r["L_obs"] * 1e3
    ax.add_patch(plt.Rectangle((-L / 2, 0), L, B_W * 1e3 / 2, fill=False, ec="c", lw=1.5))
    ax.set_xlabel("z (mm)"); ax.set_ylabel("y (mm)"); ax.set_aspect("equal")
    ax.set_title("Campo elétrico no guia (centroides dos tetraedros próximos a x = a/2); retângulo = obstáculo")
    plt.tight_layout(); plt.savefig(fname, dpi=140)
    print("Figura salva em", fname)


if __name__ == "__main__":
    use_gmsh = "--gmsh" in sys.argv
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "p1"
    if which == "p1":
        print_p1(run_p1(use_gmsh, "--fine" in sys.argv))
    else:
        nx = int(sys.argv[sys.argv.index("--nx") + 1]) if "--nx" in sys.argv else 8
        out = run_p2(use_gmsh, nx)
        plot_slice(out["lambda_g"])
        plt.show()
