import numpy as np
import matplotlib.pyplot as plt
import setup as stp
import Maxwell2D as Max
import mesh_reader as msh
import fonte_gpr as fg

### Driver: GPR 2D (modo TM) com antena Tx Ricker e receptor Rx -> A-scan

C0 = 299792458.0
N = 5
ARQ_MALHA = 'Trabalho Final/malhas/cilindro_enterrado_furo_PEC.msh'

VX, VY, EToV, BCTags = msh.MeshReader2D(ARQ_MALHA)
malha = stp.StartUp2D(N, EToV, VX, VY)

# ---------------------------- antena Tx / Rx ---------------------------------
# Unidades normalizadas (c = 1): frequencia em 1/m  =  f[Hz] / c0
F_C_HZ = 300e6                       # frequencia central do Ricker
fc = F_C_HZ / C0                     # ~ 1.0 [1/m]  (lambda_c ~ 1 m no ar)

Y_ANT = 0.00                         # altura das antenas (a interface ar/solo esta em y = -0.15)
OFFSET = 0.20                        # distancia Tx-Rx
tx = fg.FonteRicker(malha, xs=-OFFSET/2, ys=Y_ANT, fc=fc)    # sigma_s = h_local/2 por padrao
rx = fg.Receptor(malha, xr=+OFFSET/2, yr=Y_ANT)
print(f"Tx: h_local = {tx.h_loc:.3f} m, sigma_s = {tx.sigma_s:.3f} m | fc = {fc:.3f} /m")

# --------------------- campos iniciais NULOS (a fonte injeta a energia) ----------------------
Hx = np.zeros((malha.Np, malha.K))
Hy = np.zeros((malha.Np, malha.K))
Ez = np.zeros((malha.Np, malha.K))

FINAL_TIME = 3.5                     # c*t em metros  (~11.7 ns)
Hx, Hy, Ez, pp, t, _ = Max.Maxwell2D(Hx, Hy, Ez, FINAL_TIME, malha, CFL=0.2, pml=True,
                                     fonte=tx, receptores=[rx], snap_every=20)

# ------------------------------------ A-scan -----------------------------------------------
t_rx, ez_rx = rx.serie()
t_ns = t_rx / C0 * 1e9
np.savez('ascan.npz', t=t_rx, t_ns=t_ns, Ez=ez_rx)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tt = np.linspace(0, FINAL_TIME, 1000)
ax[0].plot(tt / C0 * 1e9, tx.forma_de_onda(tt), 'k')
ax[0].set(title='Fonte Jz(t): Ricker', xlabel='t [ns]', ylabel='amplitude')
ax[1].plot(t_ns, ez_rx, 'r')
ax[1].set(title='A-scan: Ez no Rx', xlabel='t [ns]', ylabel='Ez')
for a in ax:
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig('ascan.png', dpi=130)
plt.show()
