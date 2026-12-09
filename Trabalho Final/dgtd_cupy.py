"""
dgtd_cupy.py
------------
Motor GPU do DGTD escrito SO EM PYTHON (CuPy), sem nenhum codigo C/CUDA.

E o mesmo calculo do Maxwell2D.py (fluxo upwind heterogeneo, PML por ADE, condutividade, fonte Ricker,
receptores), com as mesmas formulas, mas com os arrays vivendo na GPU e as contas reorganizadas
para lancar MENOS operacoes pequenas por passo (de ~560 no codigo NumPy original para ~220):

  * todas as variaveis num unico array de estado   S (Np, 7, K) = [Hx, Hy, Ez, Px, Py, Qx, Qy]
    (sem PML: S (Np, 3, K)); o passo Runge-Kutta atualiza todas de uma vez;
  * os 3 campos (Hx, Hy, Ez) sao tratados juntos nas faces (um unico "gather", um unico produto por LIFT)
    e no operador de derivada (uma unica multiplicacao [Dr; Ds] @ U);
  * constantes (normais, Fscale, impedancias, 1/2 do upwind) sao multiplicadas UMA vez antes do laco.

Como e so CuPy, cada linha abaixo e uma operacao de array igual a de NumPy: da para ler e alterar sem
conhecer CUDA. A contrapartida e que cada operacao e um lancamento separado na placa (a versao com
kernels fundidos, dgtd_gpu.py, faz o mesmo trabalho em 21 lancamentos por passo).

Uso normal: voce NAO chama este modulo. Defina  DGTD_BACKEND=cupy  (ou Maxwell2D.BACKEND = 'cupy').
O Maxwell2D() despacha para ca com a mesma assinatura e o mesmo retorno.
"""
import numpy as np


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
    nome = cp.cuda.runtime.getDeviceProperties(0)['name']
    return nome.decode() if isinstance(nome, bytes) else str(nome)


def integrar_cupy(Hx, Hy, Ez, FinalTime, malha, dt, pml, sig, fonte, receptores, snap_every, rk, verbose=True):
    """Integra de t = 0 ate FinalTime com passo `dt` (mesmo laco do Maxwell2D.py).

    sig : (sigmax, sigmay, dx_sigmax, dy_sigmay) se pml, senao None
    rk  : (rk4a, rk4b, rk4c)
    Retorna (Hx, Hy, Ez, pp, t, erro) como o Maxwell2D original; os receptores sao preenchidos (rx.t, rx.Ez).
    """
    cp = _importa_cupy()
    rk4a, rk4b, rk4c = rk
    Np, K = malha.Np, malha.K
    Nf = malha.Nfp * malha.Nfaces                      # nos de face por elemento
    V = 7 if pml else 3                                # numero de variaveis de estado
    f64 = np.float64
    dev = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=f64))     # CPU -> GPU

    # ------------------ mapas de face: indices (Nf, 3, K) no vetor de estado achatado S.reshape(-1) ------------------
    # No NumPy original: Hx_flat[vmapM] com indice Fortran v = n + Np*k. Aqui o estado e S[n, c, k]  ->  n*V*K + c*K + k.
    vM = np.asarray(malha.vmapM).reshape((Nf, K), order='F')
    vP = np.asarray(malha.vmapP).reshape((Nf, K), order='F')
    ehB = np.zeros(Nf * K, dtype=bool)
    ehB[np.asarray(malha.mapB)] = True                 # faces de contorno (PEC): sem vizinho
    ehB = ehB.reshape((Nf, K), order='F')
    vP = np.where(ehB, vM, vP)                         # no contorno o "vizinho" e o proprio no (+ inverte Ez abaixo)
    c3 = np.arange(3)[None, :, None]                   # (1, 3, 1): Hx, Hy, Ez
    idx = lambda v: ((v % Np)[:, None, :] * V * K + c3 * K + (v // Np)[:, None, :]).astype(np.int64)
    iM, iP = cp.asarray(idx(vM)), cp.asarray(idx(vP))
    sgn = np.ones((Nf, 3, K))
    sgn[:, 2, :] = np.where(ehB, -1.0, 1.0)            # PEC: Ez+ = -Ez-  ->  dEz = 2 Ez- ; dHx = dHy = 0
    sgn = dev(sgn)

    # ------------------ constantes: fluxo upwind  Q = fZp*dHt + fZ1*dEz,  dHt = -ny*dHx + nx*dHy ------------------
    nx, ny, Zm, fZp, fZ1, Fsc = (np.asarray(a) for a in (malha.nx, malha.ny, malha.Zm, malha.fZp, malha.fZ1, malha.Fscale))
    cQ = dev(np.stack([-fZp * ny, fZp * nx, fZ1], axis=1))                              # (Nf, 3, K): Q = sum_c cQ*dU_c
    cF = dev(np.stack([Fsc * ny * Zm / 2.0, -Fsc * nx * Zm / 2.0, -Fsc / 2.0], axis=1))  # F = Fscale*fluxo/2, por campo
    LIFT = dev(malha.LIFT)                                                              # (Np, Nf)
    D2 = dev(np.vstack([malha.Dr, malha.Ds]))                                           # (2Np, Np): [Dr; Ds]
    rx_, sx_, ry_, sy_ = (dev(a)[:, None, :] for a in (malha.rx, malha.sx, malha.ry, malha.sy))   # (Np, 1, K)
    iMu, iEps = np.asarray(malha.invMu), np.asarray(malha.invEps)
    invM = dev(np.stack([iMu, iMu, iEps], axis=1))                                      # (Np, 3, K)
    cEps = dev(malha.cond_sobre_eps)                                                    # (Np, K)

    # ------------------ PML (ADE) ------------------
    if pml:
        sgx, sgy, dsx, dsy = (np.asarray(a) for a in sig)
        Sxy = dev(np.stack([sgx, sgy], axis=1))             # [sigma_x, sigma_y]
        nSxy = dev(-np.stack([sgx, sgy], axis=1))
        Syx = dev(np.stack([sgy, sgx], axis=1))             # [sigma_y, sigma_x]
        dsxE, dsyE = dev(dsx * iEps), dev(dsy * iEps)       # d(sigma)/d(x ou y) / eps_r

    # ------------------ fonte: Jz/eps_r em forma densa (Np, K) ------------------
    G = None
    if fonte is not None:
        Gh = np.zeros((Np, K))
        Gh[:, np.asarray(fonte.k)] = fonte.gk
        G = dev(Gh)

    # ------------------ estado ------------------
    S = cp.zeros((Np, V, K), dtype=f64)
    S[:, 0, :], S[:, 1, :], S[:, 2, :] = dev(Hx), dev(Hy), dev(Ez)
    res = cp.zeros((Np, V, K), dtype=f64)                   # registrador residual do RK de baixo armazenamento
    R = cp.zeros((Np, V, K), dtype=f64)                     # lado direito (RHS)

    # ------------------ receptores (gravam na GPU, sem sincronizar a cada passo) ------------------
    nrx = len(receptores)
    nsteps, tt = 0, 0.0                                     # mesma acumulacao de tempo do laco principal
    while tt < FinalTime:
        tt += dt
        nsteps += 1
    if nrx:
        rowsT = dev(np.array([rx.row for rx in receptores]).T)                  # (Np, nrx)
        kidx = cp.asarray(np.array([rx.k for rx in receptores], dtype=np.int64))
        rec = cp.zeros((max(nsteps, 1), nrx), dtype=f64)

    # vistas (sem copia) dos arrays de estado e de RHS, criadas uma vez. As contas "no proprio R" usam cp.add(.., out=R3) etc.:
    # escrever  R[:, :3] += x  faria uma copia extra (o Python regrava a fatia) e  R3 += x  dentro de rhs() criaria uma variavel local.
    Sf = S.reshape(-1)
    S3, Sez = S[:, :3, :], S[:, 2, :]
    R0, R1, Rez, R3 = R[:, 0], R[:, 1], R[:, 2], R[:, :3]
    if pml:
        Sh, Sdh, Sq = S[:, 0:2], S[:, 4:2:-1], S[:, 5:7]            # [Hx,Hy] ; [Py,Px] ; [Qx,Qy]
        S_Hyx = S[:, 1::-1]                                          # [Hy,Hx]
        Sqy, Sqx = S[:, 6], S[:, 5]
        Rp, Rq, Rh = R[:, 3:5], R[:, 5:7], R[:, 0:2]

    def rhs(wave):
        """R <- lado direito das equacoes de Maxwell em todas as variaveis de S (mesmas formulas do NumPy)."""
        # --- 1. saltos (M - P) nas faces para Hx, Hy, Ez de uma vez, com a condicao PEC ---
        dU = Sf[iM] - Sf[iP] * sgn                                  # (Nf, 3, K)
        Q = (cQ * dU).sum(axis=1)                                   # (Nf, K)   upwind
        F = cF * Q[:, None, :]                                      # (Nf, 3, K) fluxos * Fscale / 2
        L = (LIFT @ F.reshape(Nf, 3 * K)).reshape(Np, 3, K)         # termo de superficie dos 3 campos

        # --- 2. derivadas de volume dos 3 campos numa unica multiplicacao ---
        U3 = cp.ascontiguousarray(S3).reshape(Np, 3 * K)
        DU = D2 @ U3                                                # (2Np, 3K)
        Dr, Ds = DU[:Np].reshape(Np, 3, K), DU[Np:].reshape(Np, 3, K)
        dX = rx_ * Dr + sx_ * Ds                                    # d/dx de [Hx, Hy, Ez]
        dY = ry_ * Dr + sy_ * Ds                                    # d/dy de [Hx, Hy, Ez]

        # --- 3. montagem:  rhsHx = -dEz/dy,  rhsHy = dEz/dx,  rhsEz = dHy/dx - dHx/dy  (+ superficie, /mu, /eps) ---
        cp.negative(dY[:, 2], out=R0)
        cp.copyto(R1, dX[:, 2])
        cp.subtract(dX[:, 1], dY[:, 0], out=Rez)
        cp.add(R3, L, out=R3)
        cp.multiply(R3, invM, out=R3)
        cp.subtract(Rez, cEps * Sez, out=Rez)                       # condutividade: - (sigma/eps) Ez

        # --- 4. PML (ADE) ---
        if pml:
            cp.multiply(Sxy, S_Hyx, out=Rp)                         # rPx = sx*Hy ; rPy = sy*Hx
            cp.multiply(nSxy, Sq, out=Rq)                           # rQx = -sx*Qx - Hy ; rQy = -sy*Qy - Hx
            cp.subtract(Rq, S_Hyx, out=Rq)
            cp.subtract(Rh, Syx * (2.0 * Sh + Sdh), out=Rh)         # rHx -= sy(2Hx+Py) ; rHy -= sx(2Hy+Px)
            cp.add(Rez, dsyE * Sqy - dsxE * Sqx, out=Rez)           # rEz += (-dsx*Qx + dsy*Qy)/eps

        # --- 5. fonte Tx:  dEz/dt = ... - Jz(t)/eps ---
        if G is not None:
            cp.subtract(Rez, G * wave, out=Rez)

    if verbose:
        print(f"[CuPy] {info_dispositivo()} | K = {K}, Np = {Np} | PML = {bool(pml)} | passos = {nsteps}")

    # ------------------ laco no tempo (identico ao do Maxwell2D.py) ------------------
    pp, t, times = [], [], []
    time, passo = 0.0, 0
    while time < FinalTime:
        for s in range(5):
            wave = float(fonte.forma_de_onda(time + rk4c[s] * dt)) if fonte is not None else 0.0
            rhs(wave)
            R *= dt                                         # res = a*res + dt*rhs
            res *= float(rk4a[s])
            res += R
            S += float(rk4b[s]) * res                       # S = S + b*res
        time += dt
        passo += 1
        if passo % 5 == 0:
            print(f"Tempo atual: {time:.4e} / {FinalTime:.4e}")
        times.append(time)
        if nrx:
            rec[passo - 1] = (rowsT * Sez[:, kidx]).sum(axis=0)             # Ez interpolado em cada Rx
        if passo % snap_every == 0:
            t.append(time)
            pp.append(np.array(cp.asnumpy(cp.ascontiguousarray(Sez))))
    print('passos =', passo)

    # ------------------ resultados ------------------
    if nrx:
        rec_h = np.asarray(cp.asnumpy(rec))[:nsteps]
        for r, rx in enumerate(receptores):
            rx.t.extend(times)
            rx.Ez.extend(rec_h[:, r].tolist())
    out = [np.array(cp.asnumpy(cp.ascontiguousarray(S[:, c, :]))) for c in range(3)]
    return out[0], out[1], out[2], pp, t, []
