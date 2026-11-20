import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# GERADOR de Gladwell COM SENSORES, fisicamente consistente e SEM frequencia de referencia (sem F0).
#
# Cada linha do Marmousi e uma camada (reticulado de Goupillaud, passo de tempo TS por indice-par) e cada canal p e um reticulado de
# Gladwell com Z_k(p) = rho_k / sqrt(1/c_k^2 - p^2).  Os canais sao ONDAS PLANAS de slowness p CONSTANTE, injetadas com atraso linear:
#       pressao na superficie  P(x, t) = pulso(t - p x)      ->      campo em qualquer x:  C_p(t - p x)
# Os N_SENS sensores (x_n = n*DX_SENS) gravam, para CADA canal p_m, a serie atrasada
#       S_n^(m)(t) = C_m(t - p_m x_n).
# Para que os atrasos caiam EXATAMENTE na grade de tempo (sem interpolar o reticulado), os canais sao  p_m = m * TS / DX_SENS,
# isto e, m amostras de atraso entre sensores vizinhos (beamforming com atraso inteiro).  Nao ha F0: a inversao empilha os sensores
#       C_m(t) = (1/N) sum_n S_n^(m)(t + p_m x_n)         (atraso-e-soma = slant-stack feito pelo proprio arranjo)
# e recupera os canais SEM ERRO (a coluna e lateralmente homogenea: os 31 sensores veem a mesma serie atrasada).
#
# Saida (dados_gladwell_sens.npz):  P_sens (n_p, N_SENS, ns_rec)   pulso nos sensores (igual em todas as colunas)
#                                   W_sens (n_col, n_p, N_SENS, ns_rec)  float32;  ns_rec = ns + atraso maximo (em amostras)
# Uso:  python gera_gladwell_sens.py [marmousi_matrizes.mat]
# ---------------------------------------------------------------------------------------------
NI = 2800            # linhas (camadas) do modelo
DX_COL = 50.0        # distancia entre colunas (m)
SIG = 3.0            # suavizacao do modelo (celulas)
N_SENS = 31          # sensores por perfil
DX_SENS = 50.0       # espacamento dos sensores (m)
N_P = 15             # canais m = 0..14
TS = 0.65e-3         # passo de tempo do reticulado (s) = dois indices; define os p_m = m*TS/DX_SENS (p_max*c_max = 0.93 para c_max = 5100)


def gladwell(c, rho, p, nt):
    ni = len(c) + 1
    ce, re = np.append(c, c[-1]), np.append(rho, rho[-1])
    ii = np.arange(1, ni - 1)
    idx = [ii[(ii + par) % 2 == 0] for par in (0, 1)]
    P = np.zeros((len(p), nt)); W = np.zeros((len(p), nt))
    for m, pm in enumerate(p):
        Z = re / np.sqrt(1.0 / ce ** 2 - pm ** 2)
        Pa = np.zeros(ni); Wa = np.zeros(ni)
        for j in range(1, nt):
            Pn = np.zeros(ni); Wn = np.zeros(ni)
            if j % 2 == 0:
                Pn[0] = 1.0 if j == 2 else 0.0
                Wn[0] = (Pn[0] + Z[0] * Wa[1] - Pa[1]) / Z[0]
            i = idx[j % 2]
            D = Z[i - 1] * Wa[i - 1] + Pa[i - 1]; U = Z[i] * Wa[i + 1] - Pa[i + 1]
            Wn[i] = (D + U) / (Z[i - 1] + Z[i]); Pn[i] = (Z[i] * D - Z[i - 1] * U) / (Z[i - 1] + Z[i])
            if (ni - 1 + j) % 2 == 0:
                D = Z[ni - 2] * Wa[ni - 2] + Pa[ni - 2]; Wn[ni - 1] = D / (2 * Z[ni - 2]); Pn[ni - 1] = D / 2
            P[m, j], W[m, j] = Pn[0], Wn[0]
            Pa, Wa = Pn, Wn
    return P, W


def atrasos():
    """atraso inteiro (em amostras de TS) do sensor n no canal m:  m*n"""
    return np.outer(np.arange(N_P), np.arange(N_SENS))


def sensores(C, ns_rec):
    """C (n_p, ns) canais -> S (n_p, N_SENS, ns_rec):  S_n^(m)[q] = C_m[q - m n]"""
    a = atrasos(); S = np.zeros((N_P, N_SENS, ns_rec), C.dtype)
    for m in range(N_P):
        for n in range(N_SENS):
            S[m, n, a[m, n]:a[m, n] + C.shape[1]] = C[m]
    return S


def coluna(args):
    k, c, rho, p, ns_rec = args
    print(f"coluna {k}", flush=True)
    P, W = gladwell(c, rho, p, 2 * len(c) + 8)
    return sensores(P[:, 0::2], ns_rec)[:, :, :], sensores(W[:, 0::2], ns_rec).astype(np.float32)


if __name__ == '__main__':
    import sys
    arq = sys.argv[1] if len(sys.argv) > 1 else 'marmousi_matrizes.mat'
    d = sio.loadmat(arq)
    dx = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    Vm = gaussian_filter(np.asarray(d['Vp'], float), sigma=SIG)[:NI]
    Rm = gaussian_filter(np.asarray(d['Rho'], float), sigma=SIG)[:NI]
    cols = np.arange(0, Vm.shape[1], int(round(DX_COL / dx)))
    p = np.arange(N_P) * TS / DX_SENS
    assert p[-1] * Vm.max() < 1.0, 'canal supercritico'
    nt = 2 * NI + 8; ns = nt // 2; ns_rec = ns + atrasos().max()
    with Pool(cpu_count()) as pool:
        res = pool.map(coluna, [(k, Vm[:, col], Rm[:, col], p, ns_rec) for k, col in enumerate(cols)])
    P_sens = res[0][0]                                   # o pulso e o mesmo em todas as colunas
    W_sens = np.array([r[1] for r in res])               # (n_col, n_p, N_SENS, ns_rec)
    np.savez('dados_gladwell_sens.npz', P_sens=P_sens, W_sens=W_sens, p=p, Vp_real=Vm[:, cols], Rho_real=Rm[:, cols],
             dx=dx, dx_col=DX_COL, N_sens=N_SENS, dx_sens=DX_SENS, Ts=TS, q_off=0, nt=nt)
    print("Dados salvos (sensores):", W_sens.shape, 'p_max*c_max =', p[-1] * Vm.max())