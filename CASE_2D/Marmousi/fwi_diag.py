# -*- coding: utf-8 -*-
# DIAGNOSTICO (nao e uma inversao): os dados enxergam o erro do modelo do layer peeling? Rode:   python fwi_diag.py        (~1 h na sua maquina)
# Avalia J ao longo do segmento ln Z(t) = (1-t) ln Z_LP + t ln Z_verdadeiro, t = 0 ... 1 (so no bloco), e o gradiente em t = 0 (derivada direcional na direcao da verdade).
# Se J cai de forma sistematica ate t = 1 e a derivada direcional e' bem negativa, os dados SAO sensiveis ao erro: o gargalo e' a otimizacao. Se J fica plano ou sobe, nao ha sensibilidade (ou o modelo c/rho esta errado).
# Opcoes (variaveis de ambiente): X0_KM=8 X1_KM=11 DIST_KM=2 TIROS_PASSO=10 FMAX=14 (ou "14,22") TS="0,0.25,0.5,0.75,1" FIM=prec1_z_x8000-11000_modelo.npz (inclui o resultado da FWI como ponto extra) NPROC
# Saida: diag_resumo.txt
import os, sys, time
import numpy as np
from multiprocessing import get_context, cpu_count
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import fwi as F
E = lambda k, v: os.environ.get(k, str(v))
MAT = E('MAT', 'marmousi_matrizes.mat'); DADOS = E('DADOS', '01_dados_61x300_s400_fino.npz'); LP = E('LP', '02_lp_61x300_s400_fino_modelo.npz')
X0, X1 = float(E('X0_KM', 8.0)), float(E('X1_KM', 11.0)); R1M = float(E('PROF_MAX_M', 3500)); DIST = float(E('DIST_KM', 2)); PASSO = int(E('TIROS_PASSO', 10))
FMAX = [float(v) for v in E('FMAX', '14').split(',')]; TS = [float(v) for v in E('TS', '0,0.25,0.5,0.75,1').split(',')]; FIM = E('FIM', 'prec1_z_x8000-11000_modelo.npz')
NP = int(E('NPROC', 0)) or cpu_count()


def main():
    F.compila(); obs = np.load(DADOS); c = F.monta_ctx(MAT, obs); Zlp = F.modelo_inicial(LP, c); Zt = c['Vc'] * c['Rc']; nz, nc = Zlp.shape
    ag = np.median(Zlp[:, nc // 2 - 5:nc // 2 + 5], axis=1) < F.AGUA_Z; R0 = int(np.argmin(ag)) if ag.any() else 0; R1 = int(R1M / c['dz'])
    C0 = int(X0 * 1000 / c['hx']); C1 = int(X1 * 1000 / c['hx']); blk = (R0, R1, C0, C1); sub = (slice(R0, R1), slice(C0, C1)); fr = Zlp[sub] < F.AGUA_Z
    shots = list(range(0, len(c['cols']), PASSO)); shots = [k for k in shots if X0 - DIST <= c['cols'][k] * c['hx'] / 1000 <= X1 + DIST]
    print(f'bloco x {X0}-{X1} km, z {R0*c["dz"]:.0f}-{R1*c["dz"]:.0f} m | {len(shots)} tiros | bandas {FMAX} Hz | t = {TS}', flush=True)
    lz, lt = np.log(Zlp[sub]), np.log(Zt[sub]); D = (lt - lz) * (~fr); out = [f'bloco {X0}-{X1} km | {len(shots)} tiros | erro medio de Z do LP: {100*np.mean(np.abs(Zlp[sub]/Zt[sub]-1)[~fr]):.2f}%']
    def modelo(t):
        Z = Zlp.copy(); Z[sub] = np.exp(lz + t * D); return Z
    with get_context('fork').Pool(NP) as pool:
        for fm in FMAX:
            t0 = time.time(); J0, g, _ = F.J_grad(Zlp, blk, fm, shots, pool); dd = float(np.sum(g * D)); cosv = dd / (np.linalg.norm(g * (~fr)) * np.linalg.norm(D) + 1e-300)
            Js = {0.0: J0}
            for t in TS:
                if t not in Js: Js[t] = F.J_grad(modelo(t), blk, fm, shots, pool, so_J=True)[0]; print(f'   [{fm:g} Hz] t={t:g}: J/J(0) = {Js[t]/J0:.4f} | {(time.time()-t0)/60:.1f} min', flush=True)
            if os.path.exists(FIM):
                d = np.load(FIM); Zf = Zlp.copy(); Zf[sub] = d['Z'][sub].astype(float); Jf = F.J_grad(Zf, blk, fm, shots, pool, so_J=True)[0]; fim = f' | J(FWI {FIM})/J(0) = {Jf/J0:.4f}'
            else: fim = ''
            ts = sorted(Js); lin = '  '.join(f't={t:g}: {Js[t]/J0:.4f}' for t in ts)
            out += [f'[{fm:g} Hz] J/J(0) ao longo do segmento: {lin}{fim}', f'[{fm:g} Hz] derivada direcional dJ/dt em t=0 (adjunto): {dd/J0:+.4f} (em unidades de J0)  | diferenca finita (J(t1)-J(0))/t1: {(Js[ts[1]]-J0)/J0/ts[1]:+.4f}  | cosseno gradiente x direcao da verdade: {cosv:+.4f}']
    open('diag_resumo.txt', 'w').write('\n'.join(out) + '\n'); print('\n' + '\n'.join(out) + '\nResumo em diag_resumo.txt')


if __name__ == '__main__':
    main()