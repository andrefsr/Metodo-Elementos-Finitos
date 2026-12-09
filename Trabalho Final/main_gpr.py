import copy
import numpy as np
import matplotlib.pyplot as plt
import setup as stp
import Maxwell2D as Max
import mesh_reader as msh
import materiais as mat
import fonte_gpr as fg

### Driver: GPR 2D (modo TM) - antena Tx Ricker + Rx, solo com permissividade e cilindro enterrado.
### Materiais (eps_r, mu_r, sigma por regiao): materiais.py -> MATERIAIS.

C0 = 299792458.0
N = 5

# ------------------------------------ alvo -----------------------------------------
# 'pec'       : cilindro metalico. Alvo = malha com furo (a parede vira PEC pelo proprio solver);
#               fundo = MESMA malha externa com o furo preenchido por solo -> subtracao exata.
# 'dieletrico': cilindro malhado com os materiais de MATERIAIS[3]; fundo = mesma malha com cilindro := solo.
ALVO = 'pec'

# ------------------------------ antena Tx / Rx -------------------------------------
F_C_HZ = 600e6          # frequencia central do Ricker [Hz]
Y_ANT = 0.00            # altura das antenas (interface ar/solo em y = -0.15; mantenha >= ~4*sigma_s acima dela)
OFFSET = 0.20           # distancia Tx-Rx [m]
FINAL_TIME = 2.6        # c*t [m]  (~8.7 ns)
RODAR_FUNDO = False      # 2a simulacao sem o cilindro, para isolar o eco do alvo


def cenarios():
    """(arquivo da malha, materiais) do caso com alvo e do caso de fundo (sem alvo)."""
    if ALVO == 'pec':
        return (('Trabalho Final/malhas/cilindro_enterrado_furo_PEC.msh', mat.MATERIAIS),
                ('cilindro_enterrado_fundo.msh', mat.MATERIAIS))
    fundo = copy.deepcopy(mat.MATERIAIS)
    fundo[3] = dict(fundo[2])
    return (('cilindro_enterrado.msh', mat.MATERIAIS), ('cilindro_enterrado.msh', fundo))


def simular(arq_malha, materiais, final_time, snap_every=20, verbose=True):
    """Roda uma simulacao completa e devolve (t, Ez_rx), a fonte, os snapshots e a malha."""
    VX, VY, EToV, BCTags, ETag = msh.MeshReader2D(arq_malha, return_regions=True)
    malha = stp.StartUp2D(N, EToV, VX, VY)
    mat.aplica_materiais(malha, ETag, materiais)               # <<< ANTES de criar a fonte

    fc = F_C_HZ / C0                                           # [1/m], pois c = 1
    tx = fg.FonteRicker(malha, xs=-OFFSET / 2, ys=Y_ANT, fc=fc)    # sigma_s = h_local/2 por padrao
    rx = fg.Receptor(malha, xr=+OFFSET / 2, yr=Y_ANT)
    if verbose:
        print(f"Tx: h_local = {tx.h_loc:.3f} m, sigma_s = {tx.sigma_s:.3f} m | fc = {fc:.3f} /m | v_max = {malha.v_max:.3f}")

    # campos iniciais NULOS (a fonte injeta a energia)
    Hx = np.zeros((malha.Np, malha.K))
    Hy = np.zeros((malha.Np, malha.K))
    Ez = np.zeros((malha.Np, malha.K))
    Hx, Hy, Ez, pp, t, _ = Max.Maxwell2D(Hx, Hy, Ez, final_time, malha, CFL=0.2, pml=True,
                                         fonte=tx, receptores=[rx], snap_every=snap_every)
    t_rx, ez_rx = rx.serie()
    return t_rx, ez_rx, tx, pp, t, malha


def main(final_time=FINAL_TIME, rodar_fundo=RODAR_FUNDO):
    (arq_alvo, mat_alvo), (arq_fundo, mat_fundo) = cenarios()

    # --- simulacao com o alvo ---
    t_rx, ez_alvo, tx, pp, t, malha = simular(arq_alvo, mat_alvo, final_time)
    t_ns = t_rx / C0 * 1e9

    # --- simulacao de fundo (sem alvo) ---
    ez_fundo = None
    if rodar_fundo:
        t_fundo, ez_fundo, *_ = simular(arq_fundo, mat_fundo, final_time, verbose=False)
        if len(t_fundo) != len(t_rx) or not np.allclose(t_fundo, t_rx):
            raise RuntimeError("alvo e fundo usaram passos de tempo diferentes; a subtracao nao e valida.")

    np.savez('ascan.npz', t=t_rx, t_ns=t_ns, Ez_alvo=ez_alvo,
             Ez_fundo=ez_fundo if ez_fundo is not None else np.nan)

    # --- graficos ---
    n_pan = 3 if ez_fundo is not None else 2
    fig, ax = plt.subplots(1, n_pan, figsize=(5 * n_pan, 4))
    tt = np.linspace(0, final_time, 1000)
    ax[0].plot(tt / C0 * 1e9, tx.forma_de_onda(tt), 'k')
    ax[0].set(title='Fonte Jz(t): Ricker', xlabel='t [ns]', ylabel='amplitude')
    ax[1].plot(t_ns, ez_alvo, 'r', label=f'com cilindro ({ALVO})')
    if ez_fundo is not None:
        ax[1].plot(t_ns, ez_fundo, 'k--', lw=1, label='fundo (sem cilindro)')
        ax[1].legend()
        ax[2].plot(t_ns, ez_alvo - ez_fundo, 'b')
        ax[2].set(title='Eco do alvo (com - fundo)', xlabel='t [ns]', ylabel='Ez')
    ax[1].set(title='A-scan: Ez no Rx', xlabel='t [ns]', ylabel='Ez')
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig('ascan.png', dpi=130)
    plt.show()


if __name__ == '__main__':
    main()
