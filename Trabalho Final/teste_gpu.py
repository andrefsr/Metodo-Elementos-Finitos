"""
teste_gpu.py
------------
Autoteste do motor GPU do DGTD (dgtd_gpu.py) na SUA placa. Rode na pasta do projeto:

    python teste_gpu.py                 (300 passos, malha do alvo PEC do main_gpr.py)
    python teste_gpu.py --passos 600
    python teste_gpu.py --backends cupy         (so a versao em Python)
    python teste_gpu.py --malha cilindro_enterrado.msh

O que ele faz:
  1. mostra a GPU, o CuPy e o CUDA que ele encontrou (e avisa se a combinacao nao serve para Pascal);
  2. roda o MESMO problema (fonte Ricker + receptores + PML + solo + cilindro PEC) na CPU (NumPy)
     e nas duas versoes da GPU - 'cupy' (so Python, dgtd_cupy.py) e 'gpu' (kernels em C, dgtd_gpu.py) -
     e compara os campos finais e os sinais dos receptores com os da CPU;
  3. mede o tempo por passo de cada um (a GPU e medida depois de um aquecimento, pois a primeira
     chamada compila/aloca) e estima quanto levaria 1 A-scan e o B-scan completo; diz qual usar.

Criterio: diferenca relativa < 1e-9 = OK (esperado ~1e-13 a 1e-15, pois so muda a ordem das somas em FP64).
Nada neste arquivo altera o seu bscan.py / main_gpr.py.
"""
import argparse
import contextlib
import io
import sys
import time

import numpy as np

TOL = 1e-9


def titulo(txt):
    print('\n' + '=' * 78 + '\n' + txt + '\n' + '=' * 78)


def silencia(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


# ----------------------------------------------------------------------------------------------
def diagnostico():
    """Devolve True se ha GPU utilizavel. Imprime tudo o que ajuda a achar o problema se nao houver."""
    titulo('1) Ambiente')
    print('Python', sys.version.split()[0], '| NumPy', np.__version__)
    try:
        import cupy as cp
    except Exception as e:
        print('CuPy NAO importou:', repr(e))
        print('\nInstalacao (1050 Ti = Pascal, sm_61 -> use CUDA 12.x, NAO o CUDA 13):')
        print('    pip uninstall cupy cupy-cuda13x            (se algum estiver instalado)')
        print('    pip install cupy-cuda12x')
        print('E mantenha o driver NVIDIA atualizado (ramo 580 e o ultimo que ainda suporta Pascal).')
        return False
    print('CuPy', cp.__version__)

    import dgtd_gpu
    if not dgtd_gpu.disponivel():
        print('CuPy importou, mas nao ha GPU CUDA utilizavel (driver NVIDIA ausente/antigo?).')
        print('Teste no terminal:  nvidia-smi')
        return False

    print('GPU:', dgtd_gpu.info_dispositivo())
    try:
        p = cp.cuda.runtime.getDeviceProperties(0)
        major, minor = int(p['major']), int(p['minor'])
        print(f'Capacidade de computacao: sm_{major}{minor}   |   multiprocessadores: {int(p["multiProcessorCount"])}')
    except Exception:
        major = minor = None
    try:
        rt, drv = cp.cuda.runtime.runtimeGetVersion(), cp.cuda.runtime.driverGetVersion()
        f = lambda v: f'{v // 1000}.{(v % 1000) // 10}'
        print(f'CUDA runtime (do CuPy): {f(rt)}   |   CUDA maximo do driver: {f(drv)}')
        if major is not None and major < 7 and rt >= 13000:
            print('\n*** AVISO: o CUDA 13 nao suporta a arquitetura Pascal. Instale cupy-cuda12x. ***')
    except Exception:
        pass
    try:
        livre, total = cp.cuda.runtime.memGetInfo()
        print(f'Memoria da GPU: {livre / 2**30:.2f} GiB livres de {total / 2**30:.2f} GiB')
    except Exception:
        pass
    return True


# ----------------------------------------------------------------------------------------------
def montar(arq_malha):
    import setup as stp
    import mesh_reader as msh
    import materiais as mat
    import main_gpr as g
    VX, VY, EToV, BCTags, ETag = silencia(msh.MeshReader2D, arq_malha, return_regions=True)
    malha = stp.StartUp2D(g.N, EToV, VX, VY)
    mat.aplica_materiais(malha, ETag, mat.MATERIAIS)               # antes de criar a fonte
    return malha, g


def problema(malha, g):
    """Campos iniciais + fonte + receptores. Os pulsos iniciais fazem a onda passar pela PML, pela
    interface ar/solo e pelo cilindro PEC mesmo numa simulacao curta."""
    import fonte_gpr as fg
    gauss = lambda x0, y0, w, a: a * np.exp(-((malha.x - x0) ** 2 + (malha.y - y0) ** 2) / w ** 2)
    Ez0 = gauss(0.60, 0.30, 0.05, 1.0) + gauss(-0.10, -0.20, 0.04, 0.7) + gauss(0.0, -0.21, 0.03, 0.5)
    Hx0 = gauss(0.60, -0.50, 0.06, 0.3)
    Hy0 = gauss(-0.70, 0.20, 0.05, -0.4)

    fc = g.F_C_HZ / g.C0
    # t0 curto so para que o Ricker ja dispare dentro de poucas centenas de passos
    tx = fg.FonteRicker(malha, xs=-g.OFFSET / 2, ys=g.Y_ANT, fc=fc, t0=0.03)
    rxs = [fg.Receptor(malha, xr=+g.OFFSET / 2, yr=g.Y_ANT),       # o Rx do B-scan
           fg.Receptor(malha, xr=-0.10, yr=-0.22),                 # no solo, perto do alvo
           fg.Receptor(malha, xr=0.60, yr=0.30)]                   # dentro da PML
    return Hx0, Hy0, Ez0, tx, rxs


def rodar(malha, g, backend, final_time):
    import Maxwell2D as Max
    Hx0, Hy0, Ez0, tx, rxs = problema(malha, g)
    t0 = time.perf_counter()
    res = silencia(Max.Maxwell2D, Hx0, Hy0, Ez0, final_time, malha, CFL=0.2, pml=True, fonte=tx,
                   receptores=rxs, snap_every=10 ** 9, backend=backend)
    return res, rxs, time.perf_counter() - t0


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# ----------------------------------------------------------------------------------------------
NOMES = {'cupy': 'GPU so Python (CuPy)', 'gpu': 'GPU kernels fundidos (C)'}


def compara(cpu, rx_c, gpu, rx_g):
    """Imprime as diferencas relativas CPU x GPU. Devolve True se tudo < TOL."""
    n_c, n_g = len(rx_c[0].t), len(rx_g[0].t)
    ok = (n_c == n_g)
    print(f'   passos: CPU = {n_c} | GPU = {n_g}  {"OK" if ok else "<-- DIFERENTE"}')
    for i, nome in enumerate(('Hx', 'Hy', 'Ez')):
        e = rel(gpu[i], cpu[i])
        ok &= e < TOL
        print(f'   campo final {nome}: dif. relativa = {e:.2e}   (max |{nome}| = {np.max(np.abs(cpu[i])):.3e})')
    for i, (rc, rg) in enumerate(zip(rx_c, rx_g)):
        e = rel(rg.serie()[1], rc.serie()[1])
        et = float(np.max(np.abs(rg.serie()[0] - rc.serie()[0]))) if n_c == n_g else float('inf')
        ok &= (e < TOL) and (et < 1e-12)
        print(f'   receptor {i}: dif. relativa = {e:.2e} | dif. nos tempos = {et:.1e} | max |Ez| = {np.max(np.abs(rc.serie()[1])):.3e}')
    if not all(np.all(np.isfinite(x)) for x in gpu[:3]):
        ok = False
        print('   *** a GPU produziu NaN/Inf ***')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--passos', type=int, default=300, help='numero aproximado de passos de tempo (padrao 300)')
    ap.add_argument('--malha', default=None, help='arquivo .msh (padrao: o alvo do main_gpr.cenarios())')
    ap.add_argument('--backends', default='cupy,gpu',
                    help="quais versoes da GPU testar: 'cupy' (so Python), 'gpu' (kernels em C) ou 'cupy,gpu' (padrao)")
    args = ap.parse_args()
    backends = [b.strip() for b in args.backends.split(',') if b.strip()]
    for b in backends:
        if b not in NOMES:
            print(f"backend desconhecido: '{b}' (use cupy, gpu)")
            return 1

    if not diagnostico():
        print('\nSem GPU utilizavel: o DGTD continua funcionando normalmente na CPU (DGTD_BACKEND=cpu).')
        return 1

    titulo('2) Malha e problema')
    import main_gpr as g0
    arq = args.malha or g0.cenarios()[0][0]
    malha, g = montar(arq)
    print(f'Malha: {arq} | K = {malha.K} elementos | N = {g.N} (Np = {malha.Np})')

    # dt vem de dentro do Maxwell2D: mede com uma janela curta na CPU (amostras do receptor = passos)
    _, rx_d, _ = rodar(malha, g, 'cpu', 0.01)
    dt = 0.01 / max(len(rx_d[0].t), 1)
    final = args.passos * dt
    print(f'dt ~ {dt:.3e}  ->  FinalTime = {final:.4f} (c*t) para ~{args.passos} passos')

    titulo('3) Equivalencia CPU x GPU')
    print('CPU (NumPy), referencia...', flush=True)
    cpu, rx_c, t_cpu = rodar(malha, g, 'cpu', final)
    n_c = len(rx_c[0].t)
    resultado = {}                                                  # backend -> (ok, ms/passo) ; None se falhou
    for b in backends:
        print(f'\n[{b}] {NOMES[b]}: aquecimento (a 1a chamada compila/aloca)...', flush=True)
        try:
            t_w = time.perf_counter()
            rodar(malha, g, b, 5 * dt)
            print(f'   aquecimento: {time.perf_counter() - t_w:.1f} s (so na 1a vez no processo)')
            gpu, rx_g, t_gpu = rodar(malha, g, b, final)
        except Exception as e:
            print(f'   *** FALHOU: {type(e).__name__}: {e}')
            resultado[b] = None
            continue
        ok = compara(cpu, rx_c, gpu, rx_g)
        print('   ->', 'EQUIVALENTE a CPU (< %.0e)' % TOL if ok else
              '*** DIVERGENCIA ACIMA DE %.0e - nao use esta versao antes de investigar (envie esta saida) ***' % TOL)
        resultado[b] = (ok, 1e3 * t_gpu / len(rx_g[0].t))

    titulo('4) Desempenho (mesmo problema, mesmos passos)')
    ms_c = 1e3 * t_cpu / n_c
    linhas = [('cpu', 'CPU (NumPy)', ms_c, True)] + [(b, NOMES[b], r[1], r[0]) for b, r in resultado.items() if r]
    for b, nome, ms, ok in linhas:
        extra = '' if b == 'cpu' else f'   speedup {ms_c / ms:5.2f}x' + ('' if ok else '   (DIVERGE: nao use)')
        print(f'{nome:28s}: {ms:8.2f} ms/passo{extra}')
    for b, r in resultado.items():
        if r is None:
            print(f'{NOMES[b]:28s}: falhou (veja acima)')
    validas = [(ms, b) for b, nome, ms, ok in linhas if ok]
    melhor = min(validas)[1] if validas else 'cpu'
    passos_a = int(round(g.FINAL_TIME / dt))
    sims = int(round((0.24 + 0.24) / 0.08)) + 1 + 1                # B-scan padrao: 7 posicoes (alvo) + 1 fundo ('unico')
    print(f'\nEstimativa (FINAL_TIME = {g.FINAL_TIME} -> ~{passos_a} passos por A-scan; B-scan padrao = {sims} simulacoes):')
    for b, nome, ms, ok in linhas:
        print(f'   {nome:28s}: 1 A-scan ~ {passos_a * ms / 1e3 / 60:6.1f} min | B-scan ~ {sims * passos_a * ms / 1e3 / 60:6.1f} min')
    print(f'\nMais rapida entre as equivalentes: {NOMES.get(melhor, "CPU (NumPy)")}')
    if melhor == 'cpu':
        print('   -> nenhuma GPU ganhou da CPU neste computador (malha pequena: o custo e lancar operacoes, nao calcular;')
        print('      e a 1050 Ti faz FP64 a 1/32 da taxa de FP32). Se for o caso, avise: o proximo passo seria FP32.')
    else:
        print(f'   -> use:  set DGTD_BACKEND={melhor}      (Windows)')
    try:
        import cupy as cp
        print(f'\nMemoria no pool do CuPy: {cp.get_default_memory_pool().total_bytes() / 2**20:.0f} MiB')
    except Exception:
        pass
    if any(r is None for r in resultado.values()):
        return 2
    return 0 if all(r[0] for r in resultado.values()) else 3


if __name__ == '__main__':
    sys.exit(main())
