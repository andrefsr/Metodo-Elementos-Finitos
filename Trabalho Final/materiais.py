"""
materiais.py
------------
Propriedades de meio por regiao (tag fisica do .msh) para o DGTD 2D - modo TM.

Equacoes (unidades normalizadas do seu codigo: c = 1, tempo = c*t em metros):

    eps_r dEz/dt = dHy/dx - dHx/dy - sigma_n*Ez - Jz
    mu_r  dHx/dt = -dEz/dy
    mu_r  dHy/dt =  dEz/dx

Fluxo numerico: upwind exato (problema de Riemann) entre meios (eps-, mu-) e (eps+, mu+),
com Z = sqrt(mu_r/eps_r). Se eps_r = mu_r = 1 em todo lugar, reduz ao seu fluxo atual (alpha = 1).

Condutividade: sigma_n = Z0 * sigma[S/m]  (em unidades normalizadas, 1/m).
"""
import numpy as np

Z0 = 376.730313668  # impedancia do vacuo [ohm]

# ======================================================================================
#  EDITE AQUI:  tag fisica do .msh  ->  propriedades do meio
#  (sigma em S/m. Tags: 1 = Ar, 2 = Solo, 3 = Cilindro dieletrico)
#
#  Cilindro PEC (o seu caso): nao tem material. E um FURO na malha (cilindro_enterrado_furo_PEC.msh),
#  e o solver ja trata a parede como PEC (toda face sem vizinho). A tag 3 so existe na malha
#  cilindro_enterrado.msh (cilindro malhado) e so e usada com ALVO = 'dieletrico' em main_gpr.py.
# ======================================================================================
MATERIAIS = {
    1: dict(nome="Ar",       eps_r=1.0, mu_r=1.0, sigma=0.0),
    2: dict(nome="Solo",     eps_r=3.0, mu_r=1.0, sigma=0.0),
    3: dict(nome="Cilindro", eps_r=1.0, mu_r=1.0, sigma=0.0),   # opcional/provisorio: so p/ ALVO = 'dieletrico'
}


def aplica_materiais(malha, ETag=None, materiais=None):
    """Anexa a `malha` os campos de material (por no) e os fatores de fluxo (por no de face).

    ETag      : vetor (K,) com a tag fisica de cada triangulo (MeshReader2D(..., return_regions=True)).
                Se None, o meio e vacuo em toda a malha.
    materiais : dict tag -> dict(eps_r, mu_r, sigma). Padrao: MATERIAIS acima.
    """
    materiais = MATERIAIS if materiais is None else materiais
    K, Np = malha.K, malha.Np
    eps = np.ones(K)
    mu = np.ones(K)
    sig = np.zeros(K)
    if ETag is not None:
        ETag = np.asarray(ETag)
        faltam = set(np.unique(ETag).tolist()) - set(materiais)
        if faltam:
            raise KeyError(f"Tags {sorted(faltam)} do .msh nao tem material definido em MATERIAIS.")
        for tag, m in materiais.items():
            sel = ETag == tag
            eps[sel], mu[sel], sig[sel] = m["eps_r"], m.get("mu_r", 1.0), m.get("sigma", 0.0)
    if np.any(eps <= 0) or np.any(mu <= 0) or np.any(sig < 0):
        raise ValueError("eps_r, mu_r devem ser > 0 e sigma >= 0.")

    nod = lambda v: np.tile(v[None, :], (Np, 1))                   # (K,) -> (Np, K)
    malha.eps_r, malha.mu_r = nod(eps), nod(mu)
    malha.invEps, malha.invMu = 1.0 / malha.eps_r, 1.0 / malha.mu_r
    malha.sigma_cond = Z0 * nod(sig)                               # condutividade normalizada [1/m]
    malha.cond_sobre_eps = malha.sigma_cond * malha.invEps
    malha.v_max = float(np.max(1.0 / np.sqrt(eps * mu)))           # maior velocidade de onda (c = 1 no vacuo)

    # Impedancia relativa por no e valores nas faces: Z- (proprio elemento) e Z+ (vizinho)
    Zf = nod(np.sqrt(mu / eps)).flatten(order="F")
    forma = (malha.Nfp * malha.Nfaces, K)
    Zm = Zf[malha.vmapM].reshape(forma, order="F")
    Zp = Zf[malha.vmapP].reshape(forma, order="F")                 # em faces de contorno vmapP == vmapM
    malha.Zm = Zm
    malha.fZp = 2.0 * Zp / (Zm + Zp)                               # fluxo: Q = fZp*dHt + fZ1*dEz
    malha.fZ1 = 2.0 / (Zm + Zp)
    return malha


def garante_materiais(malha):
    """Se nenhum material foi aplicado, assume vacuo (comportamento anterior do seu codigo)."""
    if not hasattr(malha, "fZp"):
        aplica_materiais(malha, None)
    return malha
