# -*- coding: utf-8 -*-
# TESTE DA FWI EM UM BLOCO SO (nao roda o modelo completo). Rode:   python fwi_teste.py
# Roda a FWI num bloco do meio do modelo, uma vez por parametrizacao (z = so Z com Gardner | zc = Z e c independentes), e gera figura e resumo de cada uma.
# Precisa dos arquivos 01_dados_... e 02_lp_..._modelo.npz (os que o fwi_tudo.py ja gerou). Retomavel: teste que ja tem arquivo e' pulado (apague para refazer).
# Saidas:  <tag>_<param>_x<a>-<b>_modelo.npz | <tag>_<param>_x<a>-<b>.npz / .png (figura: verdadeiro, inicial, FWI, erros) | <tag>_resumo.txt     (tag = pesado1, ou teste2 com TESTE2=1)
# Ajuste tudo por variavel de ambiente, ex.:   QUICK=1 python fwi_teste.py     (medir tempo: 1 banda, 3 iteracoes, so param z)
#   TESTE2=1 python fwi_teste.py   CONTINUA o resultado do teste anterior (teste_z_x...): so banda 22 Hz, 20 iteracoes, um tiro a cada 250 m, so param z  -> teste2_z_x...
import os, sys, subprocess, time
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
E = lambda k, v: os.environ.get(k, str(v))
os.environ.setdefault('SUAV_M', '300,150,60'); os.environ.setdefault('PRECOND_P', '0.5')      # TESTE NOVO (padrao): suavizacao multiescala do gradiente + equalizacao em profundidade (fwi.py). Para desligar: SUAV_M= PRECOND_P=0
QUICK = int(E('QUICK', 0)); TESTE2 = int(E('TESTE2', 0)); TAG = E('TAG', 'teste2' if TESTE2 else 'pesado1')
MAT = E('MAT', 'marmousi_matrizes.mat')
DADOS = E('DADOS', '01_dados_61x300_s400_fino.npz'); LP = E('LP', '02_lp_61x300_s400_fino_modelo.npz')
X0_KM = float(E('X0_KM', 8.0)); X1_KM = float(E('X1_KM', 11.0))          # bloco testado (km); 8 a 11 km tem camadas inclinadas e falhas
PROF_MAX_M = E('PROF_MAX_M', 3500)
BANDAS = E('BANDAS', '22' if (QUICK or TESTE2) else '8,14,22'); ITER = E('ITER', 3 if QUICK else 20)      # padrao = SERVICO PESADO (~12 h): rel, 3 bandas, 20 iteracoes
TIROS_PASSO = E('TIROS_PASSO', 5 if TESTE2 else 10); DIST_KM = E('DIST_KM', 2)      # padrao: um tiro a cada 500 m a ate 3 km do bloco | TESTE2: um a cada 250 m a ate 2 km
PARAMS = E('PARAMS', 'rel').split(',')
NPROC = os.environ.get('NPROC')                                            # vazio: escolhe pela RAM livre (~1,4 GB por processo)


def nproc_auto(gb=1.4):
    try: mem = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) / 1e6
    except Exception: return os.cpu_count()
    return max(1, min(os.cpu_count(), int(0.8 * mem / gb)))


if __name__ == '__main__':
    import fwi_tudo as T                                                    # reaproveita a juncao/figura do fwi_tudo.py
    T.SOBREP_KM = 0.5; resumo = []; t0 = time.time()
    for p in PARAMS:
        pref = f'{TAG}_{p}_x{X0_KM*1000:.0f}-{X1_KM*1000:.0f}'; arq = pref + '_modelo.npz'; ini = E('INICIO', f'teste_{p}_x{X0_KM*1000:.0f}-{X1_KM*1000:.0f}_modelo.npz') if TESTE2 else LP
        if TESTE2 and not os.path.exists(ini): sys.exit(f'TESTE2 precisa do resultado do teste anterior: {ini} (rode antes: python fwi_teste.py)')
        if os.path.exists(arq): print('(ja existe, pulando)', arq)
        else:
            env = dict(os.environ); env.update({k: str(v) for k, v in dict(BANDAS=BANDAS, ITER=ITER, TIROS=TIROS_PASSO, DIST_KM=DIST_KM, X0_KM=X0_KM, X1_KM=X1_KM, R1_M=PROF_MAX_M, PARAM=p, NPROC=NPROC or nproc_auto()).items()})
            print(f'\n[{time.strftime("%H:%M:%S")}] >> FWI do bloco {X0_KM:g}-{X1_KM:g} km | PARAM={p} | bandas {BANDAS} | {ITER} iter | NPROC={env["NPROC"]}', flush=True)
            r = subprocess.run([sys.executable, 'fwi.py', MAT, DADOS, ini, pref], env=env)
            if r.returncode != 0: sys.exit('ERRO na FWI')
        T.junta([arq], pref); d = np.load(arq); h = d['hist']
        Zt, Z0, Z = d['Ztrue'].astype(float), d['Z0'].astype(float), d['Z'].astype(float); R0, R1, C0, C1 = [int(v) for v in d['blk']]; sl = (slice(R0, R1), slice(C0, C1)); m = Zt[sl] > 2e6
        e0 = 100 * np.mean(np.abs(Z0[sl] / Zt[sl] - 1)[m]); e1 = 100 * np.mean(np.abs(Z[sl] / Zt[sl] - 1)[m])
        linha = f'PARAM={p}: erro medio de Z vs verdadeiro  inicial {e0:.2f}%  ->  final {e1:.2f}% | J/J0 por banda: ' + ', '.join(f'{x[0]:g} Hz: {x[1]:.3f}' for x in h)
        if 'C' in d.files: Ct = d['Ctrue'].astype(float); linha += f' | erro de c final {100*np.mean(np.abs(d["C"][sl].astype(float)/Ct[sl]-1)[m]):.2f}%'
        resumo.append(linha); print(linha, flush=True)
    open(f'{TAG}_resumo.txt', 'w').write('\n'.join(resumo) + '\n'); print(f'\nPRONTO em {(time.time()-t0)/60:.1f} min. Resumo em {TAG}_resumo.txt')