import io
import os
import json
import hashlib
import contextlib
import numpy as np
import matplotlib.pyplot as plt
import setup as stp
import Maxwell2D as Max
import mesh_reader as msh
import materiais as mat
import fonte_gpr as fg
import main_gpr as g                 # parametros da antena (F_C_HZ, Y_ANT, OFFSET, SIGMA_S, ALVO...)
import gerar_malha_gpr as geo        # geometria do alvo (XC, YC, RAIO, Y_INT) para a curva otica

### B-scan 2D: repete a simulacao varrendo a posicao do par Tx-Rx ao longo de x.
### A POSICAO DA ANTENA E O 'x_centro' (ponto medio Tx-Rx): Tx em x_centro - OFFSET/2, Rx em x_centro + OFFSET/2.

# ------------------------------ parametros da varredura ------------------------------
X_INICIO, X_FIM, PASSO = -0.24, 0.24, 0.08    # posicoes do ponto medio Tx-Rx [m]  (7 posicoes)
FINAL_TIME = g.FINAL_TIME                     # c*t [m]
FUNDO = 'unico'     # 'unico': so uma simulacao de fundo (na posicao mais central), reusada em todas;
                    #          testado: fundo em x=0 vs x=0.24 difere de 0.13% do pico do eco
                    # 'exato': uma simulacao de fundo POR posicao (2x mais lento, sem a aproximacao)
PASTA_CACHE = 'bscan_cache'                   # cada simulacao concluida e salva aqui; reexecutar retoma de onde parou
ARQ_SAIDA = 'bscan.npz'


def preparar(arq_malha, materiais):
    VX, VY, EToV, BCTags, ETag = msh.MeshReader2D(arq_malha, return_regions=True)
    malha = stp.StartUp2D(g.N, EToV, VX, VY)
    mat.aplica_materiais(malha, ETag, materiais)
    return malha


def rodar_posicao(malha, x_centro, final_time):
    """Uma simulacao (um A-scan) com o par Tx-Rx centrado em x_centro. Devolve (t, Ez_rx)."""
    fc = g.F_C_HZ / g.C0
    tx = fg.FonteRicker(malha, xs=x_centro - g.OFFSET / 2, ys=g.Y_ANT, fc=fc, sigma_s=g.SIGMA_S)
    rx = fg.Receptor(malha, xr=x_centro + g.OFFSET / 2, yr=g.Y_ANT)
    Z = np.zeros((malha.Np, malha.K))
    with contextlib.redirect_stdout(io.StringIO()):                    # silencia o print de cada passo
        Max.Maxwell2D(Z.copy(), Z.copy(), Z.copy(), final_time, malha, CFL=0.2, pml=True,
                      fonte=tx, receptores=[rx], snap_every=10**9)
    return rx.serie()


def caminho_cache(tipo, x):
    return os.path.join(PASTA_CACHE, f'{tipo}_{x:+.4f}.npz')


def assinatura(tipo, final_time):
    """Impressao digital de tudo que influencia o resultado de uma simulacao (exceto a posicao x).
    Se qualquer parametro, material ou o proprio arquivo de malha mudar, o cache correspondente e descartado."""
    (arq_a, mat_a), (arq_f, mat_f) = g.cenarios()
    arq, materiais = (arq_a, mat_a) if tipo == 'alvo' else (arq_f, mat_f)
    with open(arq, 'rb') as f:
        hash_malha = hashlib.md5(f.read()).hexdigest()
    d = dict(tipo=tipo, arq=arq, hash_malha=hash_malha, materiais=materiais, N=g.N, F_C_HZ=g.F_C_HZ,
             Y_ANT=g.Y_ANT, OFFSET=g.OFFSET, SIGMA_S=g.SIGMA_S, final_time=final_time)
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


def obter(tipo, x, malha_fn, final_time):
    """Le do cache (se a assinatura bater) ou roda a simulacao (malha_fn so e chamada se for preciso rodar)."""
    arq, assin = caminho_cache(tipo, x), assinatura(tipo, final_time)
    if os.path.exists(arq):
        d = np.load(arq)
        if 'assin' in d.files and str(d['assin']) == assin:
            return d['t'], d['ez']
        print(f"   (cache de {tipo} em x = {x:+.3f} desatualizado: parametros/malha mudaram; recalculando)", flush=True)
    t, ez = rodar_posicao(malha_fn(), x, final_time)
    np.savez(arq, t=t, ez=ez, assin=assin)
    return t, ez


def tempo_otico_eco(x_centro):
    """Caminho otico (em c*t) Tx -> topo do alvo -> Rx, com refracao ar/solo (principio de Fermat), eco do ponto
    mais rapido da metade superior do cilindro. Aproximacao de otica geometrica."""
    n_ar = np.sqrt(mat.MATERIAIS[1]['eps_r'] * mat.MATERIAIS[1]['mu_r'])
    n_solo = np.sqrt(mat.MATERIAIS[2]['eps_r'] * mat.MATERIAIS[2]['mu_r'])
    th = np.linspace(0, np.pi, 361)
    qx, qy = geo.XC + geo.RAIO * np.cos(th), geo.YC + geo.RAIO * np.sin(th)
    x1 = np.linspace(-0.8, 0.8, 3201)

    def perna(xa):                                    # menor tempo antena -> ponto do cilindro, por cada ponto
        ar = n_ar * np.hypot(x1 - xa, g.Y_ANT - geo.Y_INT)                          # (x1,)
        solo = n_solo * np.hypot(qx[:, None] - x1[None, :], qy[:, None] - geo.Y_INT)  # (theta, x1)
        return (ar[None, :] + solo).min(axis=1)
    L = perna(x_centro - g.OFFSET / 2) + perna(x_centro + g.OFFSET / 2)
    return L.min()


def main(x_inicio=X_INICIO, x_fim=X_FIM, passo=PASSO, final_time=FINAL_TIME, fundo=FUNDO):
    os.makedirs(PASTA_CACHE, exist_ok=True)
    xs = np.round(np.arange(x_inicio, x_fim + passo / 2, passo), 6)
    lim = g.OFFSET / 2 + 3 * g.SIGMA_S
    if np.abs(xs).max() + lim > 0.5:
        print(f"AVISO: com a antena em |x| = {np.abs(xs).max() + g.OFFSET/2:.2f} m a fonte encosta na PML (comeca em 0.5 m).")

    (arq_alvo, mat_alvo), (arq_fundo, mat_fundo) = g.cenarios()
    cache_m = {}
    def pegar(chave, arq, materiais):                 # carrega cada malha uma unica vez, e so se for preciso rodar
        if chave not in cache_m:
            cache_m[chave] = preparar(arq, materiais)
        return cache_m[chave]
    malha_alvo = lambda: pegar('alvo', arq_alvo, mat_alvo)
    malha_fundo = lambda: pegar('fundo', arq_fundo, mat_fundo)

    x_ref = xs[np.argmin(np.abs(xs))]                 # posicao mais central (fundo 'unico')
    alvo, bg, t = [], [], None
    for i, x in enumerate(xs):
        print(f"[{i + 1}/{len(xs)}] x_centro = {x:+.3f} m  (Tx = {x - g.OFFSET/2:+.3f}, Rx = {x + g.OFFSET/2:+.3f})", flush=True)
        t_a, ez_a = obter('alvo', x, malha_alvo, final_time)
        xf = x if fundo == 'exato' else x_ref
        t_f, ez_f = obter('fundo', xf, malha_fundo, final_time)
        if t is None:
            t = t_a
        if len(t_a) != len(t) or len(t_f) != len(t) or not (np.allclose(t_a, t) and np.allclose(t_f, t)):
            raise RuntimeError("passos de tempo diferentes entre simulacoes; a subtracao nao e valida.")
        alvo.append(ez_a)
        bg.append(ez_f)
    alvo, bg = np.array(alvo), np.array(bg)
    eco = alvo - bg
    t_ns = t / g.C0 * 1e9
    np.savez(ARQ_SAIDA, x=xs, t=t, t_ns=t_ns, alvo=alvo, fundo=bg, eco=eco, fundo_modo=fundo)

    # ---- curva otica e picos observados ----
    fc = g.F_C_HZ / g.C0
    L_dir = g.OFFSET
    janela = t < 1.5 / fc + L_dir + 0.5
    i_dir = np.argmax(np.abs(bg[len(xs) // 2][janela]))              # pico do pulso direto (mesmo em todas as posicoes)
    t_dir = t[i_dir]
    t_prev = np.array([t_dir + tempo_otico_eco(x) - L_dir for x in xs])
    t_obs = t[np.argmax(np.abs(eco), axis=1)]
    print("\n x_centro [m] | pico do eco [c*t] | previsto (otica) [c*t] | diferenca")
    for x, to, tp in zip(xs, t_obs, t_prev):
        print(f"   {x:+.3f}     |      {to:.3f}        |        {tp:.3f}          |  {to - tp:+.3f}")

    # ---- figura ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for a, dado, tit in ((ax[0], alvo, 'B-scan bruto (com alvo)'), (ax[1], eco, 'B-scan do eco (com alvo - fundo)')):
        v = np.abs(dado).max()
        im = a.pcolormesh(xs, t_ns, dado.T, cmap='seismic', vmin=-v, vmax=v, shading='nearest')
        a.set(title=tit, xlabel='posição do centro Tx–Rx  x [m]')
        plt.colorbar(im, ax=a, label='Ez')
    ax[0].set_ylabel('t [ns]')
    ax[1].plot(xs, t_prev / g.C0 * 1e9, 'k--', lw=1.3, label='óptica geométrica (aprox.)')
    ax[1].plot(xs, t_obs / g.C0 * 1e9, 'ko', ms=4, mfc='none', label='pico do eco (simulação)')
    ax[1].legend(loc='lower right')
    ax[0].invert_yaxis()
    fig.suptitle(f'B-scan GPR 2D — alvo: {g.ALVO}, fundo: {fundo}, {len(xs)} posições', y=1.0)
    fig.tight_layout()
    fig.savefig('bscan.png', dpi=130)
    plt.show()
    return xs, t, alvo, bg, eco


if __name__ == '__main__':
    main()
