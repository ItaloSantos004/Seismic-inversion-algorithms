# -*- coding: utf-8 -*-
# Roda TODO o metodo em sequencia: 1) gera os dados  2) layer peeling  3) FWI por blocos  4) junta os blocos + figura  [5-6) fase fina opcional]
# Uso:  python fwi_tudo.py            (edite a secao CONFIGURACAO abaixo; qualquer variavel tambem pode ser trocada por ambiente: ex. N_SENS=31 python fwi_tudo.py)
# Retomavel: etapa cujo arquivo de saida ja existe e' pulada (se parar no meio da FWI, os blocos ja prontos sao reaproveitados) (apague o arquivo para refazer). Todos os arquivos de saida comecam com o numero da etapa.
#
#   Nomes (PRE = <sensores>x<espacamento>_s<sigma da fonte>_<fino|grosso>, ex.: 61x300_s400_fino):
#   01_dados_<PRE>.npz                  dados "da Terra" (fwi_geracao.py)
#   02_lp_<PRE>_modelo.npz              resultado do layer peeling (entrada da FWI); + 02_lp_<PRE>_imp.pdf e _erros.txt   (FIGS=1: tambem vel, rho e imp_suav)
#   03_fwi_<PRE>_x<a>-<b>_modelo.npz        FWI de cada bloco, a-b em metros (intermediario: apagado depois de juntar, se LIMPA_BLOCOS=1)
#   04_fwi_<PRE>.npz / .png             blocos juntos (rampa na sobreposicao) e figura: verdadeiro | layer peeling | FWI | erros
#   05_fwifino_<PRE>_x<a>-<b>.npz       (so se FASE_FINA=1) FWI na malha fina (dz = 1,25 m), partindo do 04
#   06_fwifino_<PRE>.npz / .png         (so se FASE_FINA=1) resultado final
import os, sys, subprocess, time, glob
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))      # trabalha na pasta deste arquivo (onde devem estar os outros codigos e o marmousi_matrizes.mat), de onde quer que seja chamado

# ============================================================ CONFIGURACAO
E = lambda k, v: os.environ.get(k, str(v))
MAT = E('MAT', 'marmousi_matrizes.mat')
N_SENS = int(E('N_SENS', 61)); DX_SENS = float(E('DX_SENS', 300)); SIGX_M = float(E('SIGX_M', 400))      # geometria e abertura da fonte
DZ_FINO_DADOS = int(E('DZ_FINO_DADOS', 1))        # 1: dados gerados na malha fina (dz = 1,25 m; evita o "crime inverso"); 0: malha grossa (2,5 m, so para teste rapido)
PERFIS = E('PERFIS', ':')                         # quais perfis gerar: ':' = todos (341); ou 'ini:fim:passo' (ex.: '100:140:1')
BLOCO_KM = float(E('BLOCO_KM', 3.0)); SOBREP_KM = float(E('SOBREP_KM', 0.75))                              # FWI em blocos de BLOCO_KM de largura (3 km = 120 colunas = 1 'tile': evita refazer o campo direto), com SOBREP_KM de sobreposicao
PROF_MAX_M = float(E('PROF_MAX_M', 3500))         # profundidade maxima atualizada pela FWI (m): 3500 = fundo do modelo completo
BANDAS_GROSSA = E('BANDAS_GROSSA', '8,14,22')   # Hz: continuacao em frequencia na malha grossa (valida ate ~25 Hz)
ITER_GROSSA = E('ITER_GROSSA', 10)                # iteracoes L-BFGS por banda
TIROS_PASSO = E('TIROS_PASSO', 6)                 # usa 1 tiro a cada TIROS_PASSO (6 = um tiro a cada 300 m; 3 = a cada 150 m, 2x mais caro)
FASE_FINA = int(E('FASE_FINA', 0))                # 1: depois da fase grossa, roda a FWI na malha fina (bandas acima de 25 Hz; ~4x mais caro por iteracao)
BANDAS_FINA = E('BANDAS_FINA', '30,38'); ITER_FINA = E('ITER_FINA', 6)
LIMPA_BLOCOS = int(E('LIMPA_BLOCOS', 1))           # 1: apaga os arquivos de cada bloco depois de juntados (so ficam os *_junto); 0: mantem
NPROC = os.environ.get('NPROC')                   # processos da FWI; se vazio, escolhe pela RAM livre (cada processo usa ~1,3 GB na malha grossa, ~2,5 GB na fina) e pelo no. de nucleos
# ============================================================

T0 = time.time(); PY = sys.executable; PRE = f'{N_SENS}x{DX_SENS:g}_s{SIGX_M:g}'.replace('.', 'p') + ('_fino' if DZ_FINO_DADOS else '_grosso')      # ex.: 61x300_s400_fino
F_DADOS = f'01_dados_{PRE}.npz'; F_LP = f'02_lp_{PRE}_modelo.npz'


def nproc_auto(gb_por_proc):
    """no. de processos que cabem na RAM disponivel (usa 80%) e nos nucleos"""
    try: mem = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) / 1e6
    except Exception: return os.cpu_count()
    return max(1, min(os.cpu_count(), int(0.8 * mem / gb_por_proc)))


def roda(cmd, env_extra=None, log=None):
    env = dict(os.environ); env.update({k: str(v) for k, v in (env_extra or {}).items()})
    print(f'\n[{time.strftime("%H:%M:%S")} | decorrido total {(time.time()-T0)/60:.1f} min] >>', ' '.join(cmd), '|', ' '.join(f'{k}={v}' for k, v in (env_extra or {}).items()), flush=True); t = time.time()
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0: sys.exit(f'ERRO na etapa: {" ".join(cmd)}')
    print(f'   (etapa levou {(time.time()-t)/60:.1f} min | decorrido total {(time.time()-T0)/60:.1f} min)', flush=True)


def blocos(x0_km, x1_km):
    """lista de faixas (a, b) em km cobrindo [x0_km, x1_km] com BLOCO_KM e SOBREP_KM de sobreposicao"""
    L = x1_km - x0_km
    if L <= BLOCO_KM: return [(x0_km, x1_km)]
    n = int(np.ceil((L - SOBREP_KM) / (BLOCO_KM - SOBREP_KM))); passo = (L - BLOCO_KM) / (n - 1) if n > 1 else 0
    return [(x0_km + i * passo, x0_km + i * passo + BLOCO_KM) for i in range(n)]


def junta(arqs, saida):
    """junta os blocos (cada *_modelo.npz da FWI traz o Z completo, so o bloco foi atualizado) com rampa linear na sobreposicao; escreve saida.npz e saida.png"""
    ds = [np.load(a) for a in arqs]; Z0 = ds[0]['Z0']; Zt = ds[0]['Ztrue']; hx = float(ds[0]['hx']); dz = float(ds[0]['dz'])
    num = np.zeros(Z0.shape); den = np.zeros(Z0.shape); numc = np.zeros(Z0.shape); tem_c = 'C' in ds[0].files; R0s, R1s, C0s, C1s = [], [], [], []
    for i, d in enumerate(ds):
        R0, R1, C0, C1 = [int(v) for v in d['blk']]; R0s.append(R0); R1s.append(R1); C0s.append(C0); C1s.append(C1)
        w = np.ones(C1 - C0); ov = max(1, int(round(SOBREP_KM * 1000 / hx)))
        if i > 0: w[:ov] = np.linspace(0, 1, ov + 2)[1:-1][:len(w[:ov])]
        if i < len(ds) - 1: w[-ov:] = np.linspace(1, 0, ov + 2)[1:-1][-len(w[-ov:]):]
        W = np.zeros(Z0.shape); W[R0:R1, C0:C1] = w[None, :]; num += W * np.log(d['Z']); den += W
        if tem_c: numc += W * np.log(d['C'])
    Z = np.where(den > 0, np.exp(num / np.maximum(den, 1e-12)), Z0); R0, R1, C0, C1 = min(R0s), max(R1s), min(C0s), max(C1s)
    hist = ds[-1]['hist']; extra = dict(C=np.where(den > 0, np.exp(numc / np.maximum(den, 1e-12)), ds[0]['C']).astype(np.float32), Ctrue=ds[0]['Ctrue']) if tem_c else {}      # PARAM=zc: c estimado tambem fica no arquivo
    np.savez_compressed(saida + '.npz', Z=Z.astype(np.float32), Z0=Z0.astype(np.float32), Ztrue=Zt.astype(np.float32), blk=np.array([R0, R1, C0, C1]), hx=hx, dz=dz, hist=hist, **extra)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sl = (slice(R0, R1), slice(C0, C1)); ext = [C0 * hx / 1000, C1 * hx / 1000, R1 * dz / 1000, R0 * dz / 1000]; v = dict(vmin=float(np.nanpercentile(Zt[sl][Zt[sl] > 2e6], 1)) / 1e6, vmax=float(np.nanpercentile(Zt[sl][Zt[sl] > 2e6], 99)) / 1e6, cmap='magma', extent=ext, aspect='auto')   # escala de cores = faixa do modelo verdadeiro
    ag = Zt[sl] < 2e6; e0 = 100 * np.abs(Z0[sl] / Zt[sl] - 1); e1 = 100 * np.abs(Z[sl] / Zt[sl] - 1); e0[ag] = np.nan; e1[ag] = np.nan
    fig, ax = plt.subplots(5, 1, figsize=(13, 17), constrained_layout=True)
    for a, (M, t) in zip(ax[:3], [(Zt[sl] / 1e6, 'Impedancia verdadeira (Marmousi suavizado)'), (Z0[sl] / 1e6, 'Modelo inicial desta fase'), (Z[sl] / 1e6, 'Resultado final (FWI)')]):
        im = a.imshow(M, **v); a.set_title(t); a.set_ylabel('Profundidade (km)'); fig.colorbar(im, ax=a, label='Z (MRayl)')
    for a, (M, t) in zip(ax[3:], [(e0, f'Erro relativo: layer peeling (medio {np.nanmean(e0):.2f}%)'), (e1, f'Erro relativo: FWI (medio {np.nanmean(e1):.2f}%)')]):
        im = a.imshow(M, vmin=0, vmax=30, cmap='viridis', extent=ext, aspect='auto'); a.set_title(t); a.set_ylabel('Profundidade (km)'); fig.colorbar(im, ax=a, label='%')
    ax[-1].set_xlabel('x (km)'); fig.savefig(saida + '.png', dpi=130); plt.close(fig)
    print(f'   {saida}.npz / .png | erro medio vs verdadeiro: inicial {np.nanmean(e0):.2f}%  ->  final {np.nanmean(e1):.2f}%')
    return saida + '.npz'


def fase_fwi(prefixo_blocos, modelo_ini, bandas, nit, extra_env, xs, gb_por_proc=1.4):
    arqs = []
    for i, (a, b) in enumerate(blocos(*xs), 1):
        pref = f'{prefixo_blocos}_x{a*1000:.0f}-{b*1000:.0f}'; arq = pref + '_modelo.npz'; arqs.append(arq)
        if os.path.exists(arq): print(f'   (ja existe, pulando) {arq}'); continue
        env = dict(BANDAS=bandas, ITER=nit, TIROS=TIROS_PASSO, X0_KM=f'{a:.3f}', X1_KM=f'{b:.3f}', R1_M=PROF_MAX_M, NPROC=NPROC or nproc_auto(gb_por_proc)); env.update(extra_env)
        roda([PY, 'fwi.py', MAT, F_DADOS, modelo_ini, pref], env)
    return arqs


if __name__ == '__main__':
    t_ini = time.time(); print(f'=== {PRE} | {N_SENS} sensores a {DX_SENS:g} m | sigma da fonte {SIGX_M:g} m | blocos de {BLOCO_KM:g} km (sobreposicao {SOBREP_KM:g} km) ===')
    # ---- 1) dados
    if os.path.exists(F_DADOS): print('(ja existe, pulando)', F_DADOS)
    else: roda([PY, 'fwi_geracao.py', MAT, PERFIS, F_DADOS], dict(DZ_FINO=DZ_FINO_DADOS, N_SENS=N_SENS, DX_SENS=DX_SENS, SIGX_M=SIGX_M))
    # ---- 2) layer peeling
    if os.path.exists(F_LP): print('(ja existe, pulando)', F_LP)
    else: roda([PY, 'fwi_inversao.py', F_DADOS], dict(TAG=F_LP.replace('_modelo.npz', ''), MAT=MAT))
    d = np.load(F_DADOS); xs = (float(d['perfis'].min()) * float(d['dx_col']) / 1000, float(d['perfis'].max()) * float(d['dx_col']) / 1000)
    print(f'x coberto pelos perfis: {xs[0]:.2f} a {xs[1]:.2f} km')
    # ---- 3) FWI por blocos (malha grossa) e 4) junta
    F4 = f'04_fwi_{PRE}'
    if os.path.exists(F4 + '.npz'): print('(ja existe, pulando)', F4 + '.npz')
    else:
        arqs = fase_fwi(f'03_fwi_{PRE}', F_LP, BANDAS_GROSSA, ITER_GROSSA, {}, xs); print('\njuntando blocos...'); junta(arqs, F4)
        if LIMPA_BLOCOS: [os.remove(a) for a in arqs]
    # ---- 5) fase fina e 6) junta
    if FASE_FINA:
        F6 = f'06_fwifino_{PRE}'
        if os.path.exists(F6 + '.npz'): print('(ja existe, pulando)', F6 + '.npz')
        else:
            arqs = fase_fwi(f'05_fwifino_{PRE}', F4 + '.npz', BANDAS_FINA, ITER_FINA, dict(DZ_FINO=1), xs, 2.6); print('\njuntando blocos da fase fina...'); junta(arqs, F6)
            if LIMPA_BLOCOS: [os.remove(a) for a in arqs]
    print(f'\nTUDO PRONTO em {(time.time()-t_ini)/60:.1f} min ({(time.time()-t_ini)/3600:.2f} h)')