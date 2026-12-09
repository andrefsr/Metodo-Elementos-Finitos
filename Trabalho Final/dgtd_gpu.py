"""
dgtd_gpu.py
-----------
Motor GPU (CuPy + kernels CUDA em C) para o integrador de Maxwell 2D TM do seu DGTD.

Mesma matematica do Maxwell2D.py (fluxo upwind heterogeneo, PML por ADE, condutividade, fonte
Ricker, receptores), reorganizada para a GPU:

  por estagio Runge-Kutta  ->  4 lancamentos (o codigo NumPy faz ~110):
     1. kernel  fluxo_faces   : salto M-P nas faces + condicao PEC + fluxo upwind  -> F
     2. gemm    [Dr;Ds] @ U   : derivadas de Hx, Hy, Ez (uma multiplicacao so)      -> DU
     3. gemm    LIFT    @ F   : termo de superficie                                  -> L
     4. kernel  atualiza_rk   : RHS (volume + superficie + PML + fonte) e passo RK de TODAS as variaveis

  Os receptores gravam na propria GPU (sem sincronizar a cada passo); so os snapshots
  (snap_every) e o resultado final voltam para a CPU.

Layouts (C-contiguos, float64):
    U  (Np, 3, K) = [Hx, Hy, Ez]        A (Np, 4, K) = [Px, Py, Qx, Qy]   (so com PML)
    DU (2Np, 3K)  = [Dr U ; Ds U]       F (3Nfp, 3, K) = fluxos [Hx, Hy, Ez] ja multiplicados por Fscale
    L  (Np, 3K)   = LIFT @ F

Uso normal: voce NAO chama este modulo. Defina  DGTD_BACKEND=gpu  (ou Maxwell2D.BACKEND = 'gpu')
e o Maxwell2D() despacha para ca com a mesma assinatura e o mesmo retorno.
"""
import numpy as np

# `KERNEL` vira "extern C __global__" no NVRTC (C++) e vazio em C puro (usado so nos testes em CPU)
_CABECALHO = r'''
#ifdef __cplusplus
#define KERNEL extern "C" __global__
#else
#define KERNEL
#endif
'''

_SRC_FLUXO = _CABECALHO + r'''
KERNEL void fluxo_faces(const double* __restrict__ U,
                        const int* __restrict__ bM, const int* __restrict__ bP,
                        const double* __restrict__ nx, const double* __restrict__ ny,
                        const double* __restrict__ Zm, const double* __restrict__ fZp,
                        const double* __restrict__ fZ1, const double* __restrict__ Fsc,
                        double* __restrict__ F, const int nface, const int K)
{
    const int fi = blockDim.x * blockIdx.x + threadIdx.x;      // no de face: (j, k) com j = fi / K
    if (fi >= nface) return;
    const int j = fi / K;
    const int k = fi - j * K;
    const int m = bM[fi];                                       // base do no "minus" em U (n*3K + k)
    const int p = bP[fi];                                       // base do no "plus"; < 0 => contorno (PEC)
    const double Hxm = U[m], Hym = U[m + K], Ezm = U[m + 2 * K];
    double dHx, dHy, dEz;
    if (p < 0) {                                                // parede PEC: sem salto magnetico, Ez reflete
        dHx = 0.0; dHy = 0.0; dEz = 2.0 * Ezm;
    } else {
        dHx = Hxm - U[p]; dHy = Hym - U[p + K]; dEz = Ezm - U[p + 2 * K];
    }
    const double nxi = nx[fi], nyi = ny[fi];
    const double dHt = -nyi * dHx + nxi * dHy;
    const double Q = fZp[fi] * dHt + fZ1[fi] * dEz;
    const double s = Fsc[fi];
    const int o = j * 3 * K + k;
    F[o]         = s * ((nyi * Zm[fi]) * Q);
    F[o + K]     = s * (((-nxi) * Zm[fi]) * Q);
    F[o + 2 * K] = s * (-Q);
}
'''

_SRC_ATUALIZA = _CABECALHO + r'''
#ifndef USE_PML
#define USE_PML 1
#endif
KERNEL void atualiza_rk(const double* __restrict__ DU, const double* __restrict__ L,
                        double* __restrict__ U, double* __restrict__ resU,
                        double* __restrict__ A, double* __restrict__ resA,
                        const double* __restrict__ rx, const double* __restrict__ sx,
                        const double* __restrict__ ry, const double* __restrict__ sy,
                        const double* __restrict__ iMu, const double* __restrict__ iEps,
                        const double* __restrict__ cEps,
                        const double* __restrict__ sgx, const double* __restrict__ sgy,
                        const double* __restrict__ dsx, const double* __restrict__ dsy,
                        const double* __restrict__ G,
                        const int nn, const int K, const int Np,
                        const double a, const double b, const double dt, const double wave)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;       // no de volume (n, k): i = n*K + k
    if (i >= nn) return;
    const int n = i / K;
    const int k = i - n * K;
    const int u0 = n * 3 * K + k;
    const int off = Np * 3 * K;                                // inicio do bloco Ds em DU

    const double Hx = U[u0], Hy = U[u0 + K], Ez = U[u0 + 2 * K];
    const double Hxr = DU[u0],       Hyr = DU[u0 + K],       Ezr = DU[u0 + 2 * K];
    const double Hxs = DU[off + u0], Hys = DU[off + u0 + K], Ezs = DU[off + u0 + 2 * K];

    const double rxi = rx[i], sxi = sx[i], ryi = ry[i], syi = sy[i];
    const double Ezx = rxi * Ezr + sxi * Ezs;                  // grad Ez
    const double Ezy = ryi * Ezr + syi * Ezs;
    const double CuHz = (rxi * Hyr + sxi * Hys) - (ryi * Hxr + syi * Hxs);   // rot H (componente z)

    const double imu = iMu[i], ieps = iEps[i];
    double rHx = (-Ezy + L[u0] / 2.0) * imu;
    double rHy = ( Ezx + L[u0 + K] / 2.0) * imu;
    double rEz = (CuHz + L[u0 + 2 * K] / 2.0) * ieps - cEps[i] * Ez;

#if USE_PML
    const int a0 = n * 4 * K + k;
    const double Px = A[a0], Py = A[a0 + K], Qx = A[a0 + 2 * K], Qy = A[a0 + 3 * K];
    const double sgxi = sgx[i], sgyi = sgy[i];
    const double rPx = sgxi * Hy;
    const double rPy = sgyi * Hx;
    const double rQx = -sgxi * Qx - Hy;
    const double rQy = -sgyi * Qy - Hx;
    rHx = rHx - sgyi * (2.0 * Hx + Py);
    rHy = rHy - sgxi * (2.0 * Hy + Px);
    rEz = rEz + (-dsx[i] * Qx + dsy[i] * Qy) * ieps;
#endif
    rEz = rEz - wave * G[i];                                    // fonte: eps_r Ez_t = ... - Jz   (G ja tem 1/eps_r)

    double r;
    r = a * resU[u0]         + dt * rHx;  resU[u0]         = r;  U[u0]         = Hx + b * r;
    r = a * resU[u0 + K]     + dt * rHy;  resU[u0 + K]     = r;  U[u0 + K]     = Hy + b * r;
    r = a * resU[u0 + 2 * K] + dt * rEz;  resU[u0 + 2 * K] = r;  U[u0 + 2 * K] = Ez + b * r;
#if USE_PML
    r = a * resA[a0]         + dt * rPx;  resA[a0]         = r;  A[a0]         = Px + b * r;
    r = a * resA[a0 + K]     + dt * rPy;  resA[a0 + K]     = r;  A[a0 + K]     = Py + b * r;
    r = a * resA[a0 + 2 * K] + dt * rQx;  resA[a0 + 2 * K] = r;  A[a0 + 2 * K] = Qx + b * r;
    r = a * resA[a0 + 3 * K] + dt * rQy;  resA[a0 + 3 * K] = r;  A[a0 + 3 * K] = Qy + b * r;
#endif
}
'''

_SRC_GRAVA = _CABECALHO + r'''
KERNEL void grava_receptores(const double* __restrict__ U, const double* __restrict__ rows,
                             const int* __restrict__ kidx, double* __restrict__ rec,
                             const int passo, const int R, const int Np, const int K)
{
    const int r = blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= R) return;
    const int k = kidx[r];
    double s = 0.0;
    for (int n = 0; n < Np; n++) s += rows[r * Np + n] * U[n * 3 * K + 2 * K + k];   // Ez interpolado em (xr, yr)
    rec[passo * R + r] = s;
}
'''

_BLOCO = 128
_cache_kernels = {}


def _importa_cupy():
    import cupy as cp
    return cp


def disponivel():
    """True se o CuPy importa e existe uma GPU CUDA utilizavel."""
    try:
        cp = _importa_cupy()
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def info_dispositivo():
    cp = _importa_cupy()
    p = cp.cuda.runtime.getDeviceProperties(0)
    nome = p['name']
    return nome.decode() if isinstance(nome, bytes) else str(nome)


def _kernel(cp, nome, src, opcoes=()):
    chave = (id(cp), nome, tuple(opcoes))
    if chave not in _cache_kernels:
        try:
            _cache_kernels[chave] = cp.RawKernel(src, nome, options=tuple(opcoes))
        except Exception as e:                                   # erro de compilacao NVRTC
            raise RuntimeError(
                f"Falha ao compilar o kernel '{nome}' na GPU: {e}\n"
                "Verifique: pacote cupy-cuda12x (a 1050 Ti e Pascal, sm_61: o CUDA 13 nao a suporta) e driver NVIDIA.") from e
    return _cache_kernels[chave]


def _host(x):
    """GPU -> CPU (no-op se ja for numpy)."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _grade(n):
    return ((int(n) + _BLOCO - 1) // _BLOCO,), (_BLOCO,)


def integrar_gpu(Hx, Hy, Ez, FinalTime, malha, dt, pml, sig, fonte, receptores, snap_every, rk, verbose=True):
    """Integra de t = 0 ate FinalTime com passo `dt` (mesmo laco do Maxwell2D.py).

    sig : (sigmax, sigmay, dx_sigmax, dy_sigmay) se pml, senao None
    rk  : (rk4a, rk4b, rk4c)
    Retorna (Hx, Hy, Ez, pp, t, erro) como o Maxwell2D original; os receptores sao preenchidos (rx.t, rx.Ez).
    """
    cp = _importa_cupy()
    rk4a, rk4b, rk4c = rk
    Np, K = malha.Np, malha.K
    Nf = malha.Nfp * malha.Nfaces
    f64, i32 = np.float64, np.int32
    dev = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=f64))
    devi = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=i32))

    # ------------------------- mapas de faces (do indice Fortran para o layout (Np,3,K)) -------------------------
    vM = np.asarray(malha.vmapM).reshape((Nf, K), order="F")
    vP = np.asarray(malha.vmapP).reshape((Nf, K), order="F")
    base = lambda v: (v % Np) * 3 * K + (v // Np)                # n*3K + k
    isb = np.zeros(Nf * K, dtype=bool)
    isb[np.asarray(malha.mapB)] = True
    isb = isb.reshape((Nf, K), order="F")
    bM = devi(base(vM))
    bP = devi(np.where(isb, -1, base(vP)))

    # ------------------------------------- constantes na GPU -------------------------------------
    nx, ny, Zm, fZp, fZ1, Fsc = (dev(a) for a in (malha.nx, malha.ny, malha.Zm, malha.fZp, malha.fZ1, malha.Fscale))
    rx_, sx_, ry_, sy_ = (dev(a) for a in (malha.rx, malha.sx, malha.ry, malha.sy))
    iMu, iEps, cEps = dev(malha.invMu), dev(malha.invEps), dev(malha.cond_sobre_eps)
    D2 = dev(np.vstack([malha.Dr, malha.Ds]))                    # (2Np, Np)
    LIFT = dev(malha.LIFT)                                       # (Np, 3Nfp)
    if pml:
        sgx, sgy, dsx, dsy = (dev(a) for a in sig)
        A = cp.zeros((Np, 4, K), dtype=f64)
        resA = cp.zeros((Np, 4, K), dtype=f64)
    else:
        sgx = sgy = dsx = dsy = cp.zeros((1,), dtype=f64)
        A = resA = cp.zeros((1,), dtype=f64)
    Gh = np.zeros((Np, K))
    if fonte is not None:
        Gh[:, np.asarray(fonte.k)] = fonte.gk
    G = dev(Gh)

    # ------------------------------------- estado -------------------------------------
    U = cp.zeros((Np, 3, K), dtype=f64)
    U[:, 0, :] = dev(Hx)
    U[:, 1, :] = dev(Hy)
    U[:, 2, :] = dev(Ez)
    resU = cp.zeros((Np, 3, K), dtype=f64)
    U2d = U.reshape(Np, 3 * K)
    DU = cp.zeros((2 * Np, 3 * K), dtype=f64)
    F = cp.zeros((Nf, 3, K), dtype=f64)
    F2d = F.reshape(Nf, 3 * K)
    L = cp.zeros((Np, 3 * K), dtype=f64)

    # ------------------------------------- receptores -------------------------------------
    R = len(receptores)
    if R:
        rows = dev(np.array([rx.row for rx in receptores]))
        kidx = devi(np.array([rx.k for rx in receptores]))
    nsteps, tt = 0, 0.0                                          # mesma acumulacao de tempo do laco principal
    while tt < FinalTime:
        tt += dt
        nsteps += 1
    rec = cp.zeros((max(nsteps * R, 1),), dtype=f64)

    # ------------------------------------- kernels -------------------------------------
    k_fluxo = _kernel(cp, "fluxo_faces", _SRC_FLUXO)
    k_atual = _kernel(cp, "atualiza_rk", _SRC_ATUALIZA, ("-DUSE_PML=%d" % (1 if pml else 0),))
    k_grava = _kernel(cp, "grava_receptores", _SRC_GRAVA) if R else None
    g_f, b_f = _grade(Nf * K)
    g_u, b_u = _grade(Np * K)
    g_r, b_r = _grade(R)
    nface, nn = i32(Nf * K), i32(Np * K)
    Ki, Npi = i32(K), i32(Np)
    args_fluxo = (U, bM, bP, nx, ny, Zm, fZp, fZ1, Fsc, F, nface, Ki)
    dti = f64(dt)

    if verbose:
        print(f"[GPU] {info_dispositivo()} | K = {K}, Np = {Np} | PML = {bool(pml)} | passos = {nsteps}")

    # ------------------------------------- laco no tempo -------------------------------------
    pp, t = [], []
    times = []
    time, passo = 0.0, 0
    while time < FinalTime:
        for s in range(5):
            wave = f64(fonte.forma_de_onda(time + rk4c[s] * dt)) if fonte is not None else f64(0.0)
            k_fluxo(g_f, b_f, args_fluxo)
            cp.matmul(D2, U2d, out=DU)
            cp.matmul(LIFT, F2d, out=L)
            k_atual(g_u, b_u, (DU, L, U, resU, A, resA, rx_, sx_, ry_, sy_, iMu, iEps, cEps,
                               sgx, sgy, dsx, dsy, G, nn, Ki, Npi, f64(rk4a[s]), f64(rk4b[s]), dti, wave))
        time += dt
        passo += 1
        if passo % 5 == 0:
            print(f"Tempo atual: {time:.4e} / {FinalTime:.4e}")
        times.append(time)
        if R:
            k_grava(g_r, b_r, (U, rows, kidx, rec, i32(passo - 1), i32(R), Npi, Ki))
        if passo % snap_every == 0:
            t.append(time)
            pp.append(np.array(_host(cp.ascontiguousarray(U[:, 2, :]))))
    print('passos =', passo)

    # ------------------------------------- resultados -------------------------------------
    if R:
        rec_h = np.asarray(_host(rec))[: nsteps * R].reshape(nsteps, R)
        for r, rx in enumerate(receptores):
            rx.t.extend(times)
            rx.Ez.extend(rec_h[:, r].tolist())
    out = [np.array(_host(cp.ascontiguousarray(U[:, c, :]))) for c in range(3)]
    return out[0], out[1], out[2], pp, t, []
