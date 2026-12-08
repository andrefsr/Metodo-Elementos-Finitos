import numpy as np
import matplotlib.pyplot as plt
import setup as stp
import Maxwell2D as Max
import mesh_reader as msh
import fonte_gpr as fg
import matplotlib.animation as animation
import matplotlib.tri as mtri

### Driver: GPR 2D (modo TM) com antena Tx Ricker e receptor Rx -> A-scan

C0 = 299792458.0
N = 5
ARQ_MALHA = 'Trabalho Final/cilindro_enterrado_furo_PEC.msh'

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

FINAL_TIME = 3.0                     # c*t em metros  (~11.7 ns)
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

ani = True
if ani == True:
    c0 = 299792458.0 # Velocidade da luz para o tempo físico

    # --- 2. CONFIGURAÇÃO DA FIGURA ESTÁTICA ---
    fig, ax = plt.subplots(figsize=(8, 6))

    # A triangulação só precisa ser calculada uma vez!
    x_flat = malha.x.flatten(order='F')
    y_flat = malha.y.flatten(order='F')
    triangulacao = mtri.Triangulation(x_flat, y_flat)

    # --- 3. A FUNÇÃO DE ATUALIZAÇÃO (O "Motor" da Animação) ---
    def desenhar_quadro(frame):
        """
        Esta função é chamada automaticamente para cada quadro do vídeo.
        O argumento 'frame' é o índice atual da lista (0, 1, 2, ...)
        """
        ax.clear() # Limpa o desenho anterior
        
        # Pega o campo e o tempo exatos deste quadro
        Ez_atual = pp[frame].flatten(order='F')
        tempo_atual = t[frame]
        tempo_fisico_ns = (tempo_atual / c0) * 1e9
        
        # Desenha o novo contorno
        ax.tricontourf(triangulacao, Ez_atual, levels=50, cmap='seismic', vmin=-1.0, vmax=1.0)
        
        # Formatação do gráfico
        ax.set_title(f'Campo Ez - Tempo: {tempo_fisico_ns:.3f} ns')
        ax.set_aspect('equal')
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        
        # Print para você acompanhar o progresso no terminal
        if frame % 10 == 0:
            print(f"Renderizando quadro {frame}/{len(pp)}...", end='\r')

    # --- 4. GERAÇÃO E SALVAMENTO DA ANIMAÇÃO ---
    print("Iniciando a renderização do vídeo...")

    # Pula de 20 em 20 índices: [0, 20, 40, 60...]
    indices_para_animar = np.arange(0, len(pp), 20) 

    # O FuncAnimation gerencia o loop automaticamente
    animacao = animation.FuncAnimation(
        fig, 
        desenhar_quadro, 
        frames=indices_para_animar, # Quantos quadros o vídeo terá
        interval=200,              # Milissegundos entre cada quadro (se for exibir na tela)
        blit=False                # Blit=False é mais seguro para tricontourf
    )

    # Salva como GIF usando o Pillow (já vem no Python)
    animacao.save('propagacao_pml.gif', writer='pillow', fps=15, dpi=100)

    print("\nRenderização concluída! Arquivo 'propagacao_pml.gif' salvo com sucesso.")
    plt.close(fig) # Limpa a memória

