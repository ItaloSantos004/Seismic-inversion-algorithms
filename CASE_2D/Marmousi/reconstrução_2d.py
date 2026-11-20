import os, sys
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool, cpu_count
from scipy.ndimage import gaussian_filter1d

# ---------------------------------------------------------------------------------------------
# INVERSAO de Gladwell por layer peeling, SEM w0 fixo e SEM F0, para dados gravados em SENSORES, separando c e rho por MINIMOS QUADRADOS.
# Recebe os arquivos de:
#   - gera_gladwell_sens.py -> dados_gladwell_sens.npz   (reticulado de Gladwell; camada k = linha k; atrasos inteiros)
#   - gera_fd1d_sens.py     -> fd1d_sens.npz             (FD 1D por canal; traz dt_rec: canais precisam de alinhamento e tau -> profundidade)
# Formato: P_sens (n_p, N_SENS, ns_rec) [pulso, igual em todas as colunas, ou (n_col, n_p, N_SENS, ns_rec)], W_sens (n_col, n_p, N_SENS, ns_rec).
# Cada canal e uma onda plana de slowness p CONSTANTE; o sensor n (x_n = n dx_sens) grava S_n^(m)(t) = C_m(t - p_m x_n).
# Passos: [ruido SNR nos sensores] -> ATRASO-E-SOMA  C_m(t) = (1/N) sum_n S_n^(m)(t + p_m x_n)  (slant-stack feito pelo arranjo; atraso por fase na
#   frequencia, exato para sinal de banda limitada) -> peeling de cada canal -> Z_p(tau) -> alinha os canais (atraso Delta tau cos(theta), so FD)
#   -> minimos quadrados  ln Z_p = ln rho + ln c - 1/2 ln(1 - p^2 c^2)  -> repete para N_tiros realizacoes de ruido e TIRA A MEDIA de c, rho, Z
#   -> converte tau em profundidade -> interpola em x para a grade completa do Marmousi -> erros (.txt) e figuras (verdadeiro/recuperado/erro %).
# Uso:  python inversao_sens.py arquivo.npz      (SNR_dB e N_tiros: no codigo, logo abaixo; MAT=caminho opcional para o marmousi_matrizes.mat)
# ---------------------------------------------------------------------------------------------
ARQUIVO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('ARQ', 'fd2d_sens.npz')
# Ruido (como no codigo antigo): edite aqui
SNR_dB = None                                    # SNR (dB) do ruido gaussiano em P e W (por coluna); None = sem ruido
N_tiros = 1                                    # numero de realizacoes de ruido; o resultado final e a media dos tiros
SEMENTE = 0
TAG = os.path.splitext(os.path.basename(ARQUIVO))[0] + (f'_SNR{SNR_dB:g}_{N_tiros}tiros' if SNR_dB is not None else '')   # prefixo das saidas
ARQ_MAT = os.environ.get('MAT', 'marmousi_matrizes.mat')   # modelo completo (so para a interpolacao horizontal); se nao existir, compara so nos perfis
INTERPOLA = True                               # interpola os perfis (a cada dx_col) para a grade completa do Marmousi e mede o erro ai
SIG_MAT, NI_MAT = 3.0, 2800                    # mesma suavizacao e numero de linhas usados nos geradores
C_MAX, C_MIN = 5100.0, 1000.0                  # limites fisicos de c
RHO_LIM = (900.0, 3000.0)
SUAVIZ_LATERAL = 0                             # sigma (em perfis) da media lateral de W antes do peeling; 0 = desligado (so FD)
REPARO_THR, REPARO_TAM = None, 17                # pixel com |ln Z - mediana lateral (REPARO_TAM perfis)| > THR e trocado pela mediana; None = desligado
SEPARACAO = 'mq'                               # 'mq' = minimos quadrados camada a camada; 'obliquo' = c da razao Z_p/Z_0 suavizada (SUAV_C), rho = Z_0/c;
                                               # 'petro' = so Z_0 e a relacao rho = A c^B (n_p = 1 bastaria; so FD)
A_RHO, B_RHO = 310.0, 0.25                     # relacao de Gardner (rho em kg/m3, c em m/s), SEM calibrar com o modelo
Z_AGUA, C_AGUA = 2.0e6, 1500.0                  # Z abaixo disso e agua: c = C_AGUA, rho = Z/c
SUAV_C = (10, 4)                               # (camadas, perfis) da suavizacao da razao Z_p/Z_0 de onde sai c (SEPARACAO = 'obliquo')
if os.environ.get('OVR'): exec(os.environ['OVR'])        # ex.: OVR="SEPARACAO='petro'" ; TAGX=nome acrescenta um sufixo as saidas (para testes em lote)
TAG += os.environ.get('TAGX', '')
N_IT_WARP = 3                                  # iteracoes da correcao do atraso cos(theta) de cada canal (so dados com dt_rec; 0 = desligado)


def peeling(P, W, ni, z_lim=None):
    """layer peeling de um canal: Z_k, k = 0..ni-1. z_lim = (Zmin, Zmax): protecao contra valores absurdos"""
    nt = len(P)
    Pi = np.zeros(nt); Wi = np.zeros(nt); Z = np.zeros(ni)
    j = np.arange(0, nt - 2, 2)
    Pi[j] = P[j + 2]; Wi[j] = W[j + 2]
    Z[0] = Pi[0] / Wi[0]
    if z_lim is not None:
        Z[0] = np.clip(Z[0], *z_lim) if np.isfinite(Z[0]) else z_lim[0]
    for i in range(1, ni):
        j = np.arange(i, nt - i, 2)
        a = Wi[j - 1] + Wi[j + 1]; b = Wi[j - 1] - Wi[j + 1]
        cc = Pi[j - 1] + Pi[j + 1]; d = Pi[j - 1] - Pi[j + 1]
        Wn = np.zeros(nt); Pn = np.zeros(nt)
        Wn[j] = 0.5 * (a + d / Z[i - 1]); Pn[j] = 0.5 * (Z[i - 1] * b + cc)
        Wi, Pi = Wn, Pn
        Z[i] = Pi[i] / Wi[i]
        if z_lim is not None:
            Z[i] = np.clip(Z[i], *z_lim) if (np.isfinite(Z[i]) and Wi[i] != 0) else Z[i - 1]
    return Z


def camadas_verdadeiras(c, rho, dz, dtau):
    """coluna fina -> camadas de mesmo tempo de ida dtau: (c, rho)  (referencia dos erros na rede de tempo)"""
    tb = np.concatenate([[0.0], np.cumsum(dz / c)]); zb = np.arange(len(c) + 1) * dz
    K = int(np.floor(tb[-1] / dtau))
    zk = np.interp(np.arange(K + 1) * dtau, tb, zb)
    Rb = np.concatenate([[0.0], np.cumsum(rho * dz)])
    h = np.diff(zk)
    return h / dtau, np.diff(np.interp(zk, zb, Rb)) / h


def separa_mq(Zp, Z0, p):
    """Separacao de rho e c por MINIMOS QUADRADOS por camada (nao linear, com limites), usando todos os canais p:
         ln Z_p = ln rho + ln c - 1/2 ln(1 - p^2 c^2),    c em [C_MIN, C_MAX], rho em RHO_LIM.
    O chute inicial e a solucao algebrica ((Z0/Zp)^2 = 1 - p^2 c^2). Retorna c, rho (ni,)"""
    ni = Zp.shape[1]
    y = (Z0[None, :] / Zp) ** 2
    c0 = np.clip(np.sqrt(np.maximum((p[1:, None] ** 2 * (1 - y[1:])).sum(0) / (p[1:] ** 4).sum(), 0.0)), C_MIN, C_MAX)
    c_sup = min(C_MAX, 0.98 / p[-1])
    c = np.zeros(ni); rho = np.zeros(ni)
    lb, ub = [C_MIN, RHO_LIM[0]], [c_sup, RHO_LIM[1]]
    for i in range(ni):
        lz = np.log(Zp[:, i])
        f = lambda x: np.log(x[1]) + np.log(x[0]) - 0.5 * np.log(np.maximum(1 - (p * x[0]) ** 2, 1e-6)) - lz
        x0 = [float(np.clip(c0[i], C_MIN + 1, c_sup - 1)), float(np.clip(Z0[i] / max(c0[i], 1.0), RHO_LIM[0] + 1, RHO_LIM[1] - 1))]
        s = least_squares(f, x0, bounds=(lb, ub), x_scale=[1000.0, 1000.0])
        c[i], rho[i] = s.x
    return c, rho


def alinha(Zp, p, c_est):
    """Zp (n_p, ni): cada canal p vive na SUA rede de tempo vertical (atraso por camada = dtau*cos(theta), cos = sqrt(1 - p^2 c^2)).
    Reamostra os canais p>0 na rede de tau_0 (p = 0) usando c_est (ni,) (interpolacao linear em ln Z), para que a camada k de todos os canais
    seja a MESMA camada fisica. Sem isso o ajuste de c e rho mistura profundidades diferentes."""
    ni = Zp.shape[1]; out = Zp.copy()
    for m in range(1, len(p)):
        cos = np.sqrt(np.clip(1 - (p[m] * c_est) ** 2, 0.05, 1))
        T = np.concatenate([[0.0], np.cumsum(cos)])
        out[m] = np.exp(np.interp(0.5 * (T[:-1] + T[1:]), np.arange(ni) + 0.5, np.log(Zp[m])))
    return out


def repara(Zp, thr, tam):
    """Zp (n_col, n_p, ni). Troca pela mediana lateral os pixels que fogem dela por mais de thr em ln Z (peeling que diverge numa faixa estreita de perfis)."""
    from scipy.ndimage import median_filter
    l = np.log(np.maximum(Zp, 1.0)); m = median_filter(l, size=(tam, 1, 1), mode='nearest')
    ruim = np.abs(l - m) > thr
    print(f"reparo: {100 * ruim.mean():.2f}% dos pixels trocados pela mediana lateral")
    return np.exp(np.where(ruim, m, l))


def c_da_razao(Za, p, suav):
    """Za (n_col, n_p, ni) alinhados. ln(Z_p/Z_0) = -1/2 ln(1 - p^2 c^2) nao depende de rho: c sai da razao suavizada (camadas, perfis)."""
    y = np.log(Za[:, 1:]) - np.log(Za[:, :1])
    if suav[0] > 0: y = gaussian_filter1d(y, max(suav[0], 1e-3), axis=2, mode='nearest')
    if suav[1] > 0: y = gaussian_filter1d(y, suav[1], axis=0, mode='nearest')
    q = np.maximum(1 - np.exp(-2 * y), 0.0)
    c2 = (p[None, 1:, None] ** 2 * q).sum(1) / (p[1:] ** 4).sum()
    return np.clip(np.sqrt(c2), C_MIN, min(C_MAX, 0.98 / p[-1]))


def separa_suave(Zall, p, n_it, suav):
    n_col = Zall.shape[0]
    c = c_da_razao(Zall, p, suav)
    for _ in range(n_it):
        Za = np.array([alinha(Zall[k], p, c[k]) for k in range(n_col)])
        c = c_da_razao(Za, p, suav)
    return c, np.clip(Zall[:, 0] / c, *RHO_LIM)


def peeling_coluna(args):
    k, P, W, p, ni = args
    pc = min(p[-1] * C_MAX, 0.99)
    z_lim = (RHO_LIM[0] * C_MIN, RHO_LIM[1] * C_MAX / np.sqrt(1 - pc ** 2))
    return k, np.array([peeling(P[m], W[m], ni, z_lim) for m in range(len(p))])        # (n_p, ni)


def separa_coluna(args):
    k, Zp, p, n_it = args
    c, rho = separa_mq(Zp, Zp[0], p)
    for _ in range(n_it):                                                               # c -> atraso de cada canal -> realinha -> separa de novo
        Za = alinha(Zp, p, c)
        c, rho = separa_mq(Za, Za[0], p)
    return k, Zp[0], c, rho


def z_de_tau(c_tau, z0, dt):
    return z0 + np.concatenate([[0.0], np.cumsum(c_tau * dt)])


def atraso_e_soma(S, p, dx_sens, Ts):
    """S (..., n_p, N, L): sensores -> canais (..., n_p, L).  C_m(t) = (1/N) sum_n S_n^(m)(t + p_m x_n).
    Atraso por fase com FFT de comprimento IMPAR (sem bin de Nyquist: o deslocamento e ortogonal e invertivel) e zero-padding."""
    N, L = S.shape[-2], S.shape[-1]
    nf = 2 * L + 1                                                  # impar
    f = np.fft.rfftfreq(nf)                                         # ciclos por amostra
    atr = np.outer(p, np.arange(N) * dx_sens) / Ts                  # (n_p, N): atraso em amostras
    fase = np.exp(2j * np.pi * f[None, None, :] * atr[:, :, None])  # (n_p, N, nf//2+1)
    F = np.fft.rfft(S, nf, axis=-1) * fase
    return np.fft.irfft(F.mean(axis=-2), nf, axis=-1)[..., :L]


def com_ruido(P, W, snr, rng):
    """ruido gaussiano em P e W: desvio = 10^(-SNR/20) * rms de cada coluna (como no codigo antigo)"""
    f = 10.0 ** (-snr / 20.0)
    rP = np.sqrt(np.mean(P ** 2)); rW = np.sqrt(np.mean(W.astype(np.float64) ** 2))
    return P + f * rP * rng.standard_normal(P.shape), W + f * rW * rng.standard_normal(W.shape)


def canais_da_coluna(args):
    """sensores de UMA coluna (com ruido opcional) -> canais P, W no formato padrao (n_p, nt): dados nos indices pares, pulso no indice 2"""
    k, Pk, Wk, p, dx_sens, Ts, q_off, nt, snr, semente = args
    if snr is not None:
        Pk, Wk = com_ruido(Pk, Wk, snr, np.random.default_rng(semente))
    C = [atraso_e_soma(X.astype(np.float64), p, dx_sens, Ts)[:, q_off:] for X in (Pk, Wk)]
    out = []
    for c_ in C:
        L = min(nt // 2, c_.shape[1]); o = np.zeros((len(p), nt)); o[:, 0:2 * L:2] = c_[:, :L]; out.append(o)
    return k, out[0], out[1]


RESUMO = []   # (nome, medio, mediano, maximo) do erro relativo (%) de cada figura


def escreve_resumo():   # 'perfis' = erro nas colunas dos perfis; 'grade completa' = apos interpolar para todas as colunas do Marmousi
    nome_txt = f'{TAG}_interpolado_erros.txt' if any('interpolado' in r[0] for r in RESUMO) else f'{TAG}_erros.txt'
    with open(nome_txt, 'w') as f:
        f.write(f'Dados: {ARQUIVO}   SNR: {SNR_dB if SNR_dB is not None else "sem ruido"} dB   tiros (media): {N_tiros}\n')
        f.write('Erro relativo (%) = 100*|reconstruido - verdadeiro|/verdadeiro\n\n')
        f.write(f"{'grandeza':52s}{'medio':>12s}{'mediano':>12s}{'maximo':>12s}\n")
        for nome, m, md, mx in RESUMO:
            f.write(f'{nome:52s}{m:12.4g}{md:12.4g}{mx:12.4g}\n')
    print('resumo:', nome_txt)


def modelo_completo(nrows, dx_prof):
    """Marmousi suavizado na grade completa, na mesma grade vertical dos dados (decimacao = dx_prof/dx_mat). Retorna (V, R, dx_col_modelo) ou None"""
    if not INTERPOLA:
        print('INTERPOLA = False: erros e figuras so nos perfis extraidos'); return None
    if not os.path.exists(ARQ_MAT):
        print('modelo completo nao encontrado (', ARQ_MAT, '): erros e figuras so nos perfis extraidos'); return None
    import scipy.io as sio
    from scipy.ndimage import gaussian_filter
    d = sio.loadmat(ARQ_MAT); dxm = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    dec = max(1, int(round(dx_prof / dxm)))
    V = gaussian_filter(np.asarray(d['Vp'], float), sigma=SIG_MAT)[:NI_MAT][::dec, ::dec][:nrows].astype(np.float32)
    R = gaussian_filter(np.asarray(d['Rho'], float), sigma=SIG_MAT)[:NI_MAT][::dec, ::dec][:nrows].astype(np.float32)
    return V, R, dxm * dec


def interpola_x(A, xp, xf):
    """Spline cubica em x, linha a linha, dos perfis (xp) para a grade completa (xf, dentro de [xp[0], xp[-1]]: sem extrapolar). NaN nos perfis -> NaN."""
    from scipy.interpolate import interp1d
    B = np.array(A, float); ruim = ~np.isfinite(B)
    if ruim.any():
        m = np.nanmean(np.where(ruim, np.nan, B), axis=1, keepdims=True); B = np.where(ruim, np.where(np.isfinite(m), m, 0.0), B)
    out = interp1d(xp, B, kind='cubic' if len(xp) >= 4 else 'linear', axis=1)(xf).astype(np.float32)
    if ruim.any():
        perto = np.clip(np.rint(xf / (xp[1] - xp[0])).astype(int), 0, len(xp) - 1); out[ruim[:, perto]] = np.nan
    return out


def mostra(arq, ref, rec, cmap, rot, tit, eixo, ylab, fator, ctx, qual):
    """Se houver modelo completo: erro nos perfis (so no .txt) + figura interpolada para a grade completa. Senao: figura dos perfis."""
    if ctx is None:                                   # sem modelo completo: nada foi interpolado, o nome nao leva 'interpolado'
        figura(arq.replace('_interpolado', ''), ref, rec, cmap, rot, tit, eixo, ylab, fator); return
    (Vf, Rf, dxc), xp = ctx
    e = 100 * np.abs(rec - ref) / np.abs(ref)
    RESUMO.append((tit + ' [perfis]', np.nanmean(e), np.nanmedian(e), np.nanmax(e)))
    xa = np.arange(Vf.shape[1]) * dxc; sel = (xa >= xp[0] - 1e-6) & (xa <= xp[-1] + 1e-6); xf = xa[sel]      # so dentro dos perfis (sem extrapolar)
    reff = {'velocity': Vf, 'density': Rf, 'impedance': Vf * Rf}[qual][:, sel]
    recf = interpola_x(rec, xp, xf)
    ext = [xf[0] / 1000, xf[-1] / 1000, eixo[2], 0]
    figura(arq, reff, recf, cmap, rot, tit, ext, ylab, fator, grupo=' [grade completa, interpolado]')


def figura(arq, ref, rec, cmap, rot, tit, eixo, ylab, fator=1.0, grupo=''):
    """3 paineis: modelo verdadeiro, reconstruido (mesma escala de cores) e erro relativo em % (jet, 0-100)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    e = 100 * np.abs(rec - ref) / np.abs(ref)
    vmin, vmax = np.nanmin(ref) / fator, np.nanmax(ref) / fator
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    ruido = f'  (SNR {SNR_dB:g} dB, {N_tiros} tiro(s))' if SNR_dB is not None else ''
    for a_, img, t_, kw, lab in (
            (ax[0], ref / fator, f'True {tit}', dict(cmap=cmap, vmin=vmin, vmax=vmax), rot),
            (ax[1], rec / fator, f'Reconstructed {tit}{ruido}', dict(cmap=cmap, vmin=vmin, vmax=vmax), rot),
            (ax[2], e, f'Relative error of {tit}  (mean {np.nanmean(e):.2f}%, median {np.nanmedian(e):.2f}%)', dict(cmap='jet', vmin=0, vmax=100), 'Relative error (%)')):
        h = a_.imshow(img, aspect='auto', extent=eixo, interpolation='nearest', **kw)
        a_.set_title(t_, fontsize=11); a_.set_ylabel(ylab); fig.colorbar(h, ax=a_, label=lab, pad=0.02)
    ax[-1].set_xlabel('Horizontal distance (km)')
    fig.tight_layout(); fig.savefig(arq, bbox_inches='tight'); plt.close(fig)
    RESUMO.append((tit + grupo, np.nanmean(e), np.nanmedian(e), np.nanmax(e)))
    print('figura:', arq)


if __name__ == '__main__':
    dados = np.load(ARQUIVO)
    assert 'P_sens' in dados.files, 'este arquivo nao tem sensores (P_sens); use gera_gladwell_sens.py ou gera_fd1d_sens.py'
    p = dados['p']
    dx_sens = float(dados['dx_sens']); Ts = float(dados['Ts']); q_off = int(dados['q_off']); nt = int(dados['nt'])
    P_sens, W_sens = dados['P_sens'], dados['W_sens']
    Vt, Rt, dx_col = dados['Vp_real'], dados['Rho_real'], float(dados['dx_col'])
    dx = float(dados['dx']) if 'dx' in dados.files else 1.25
    X0 = float(dados['x0']) if 'x0' in dados.files else 0.0      # posicao (m) do primeiro perfil (FD 2D: centro da 1a janela de sensores)
    n_col, n_p = W_sens.shape[0], len(p)
    assert n_p > 1, 'minimos quadrados precisam de mais de um canal (n_p > 1)'
    fd = 'dt_rec' in dados.files                                # FD / Riccati: canais precisam de alinhamento; Gladwell: camada k = linha k
    ni = (nt - 8) // 2 - 2                                      # camadas recuperaveis (o peeling perde as 2 ultimas)
    if not fd:
        ni = min(ni, Vt.shape[0])
    n_it = N_IT_WARP if fd else 0
    C_ac = np.zeros((n_col, ni)); R_ac = np.zeros((n_col, ni)); Z_ac = np.zeros((n_col, ni))
    print(f'{n_col} perfis, {n_p} canais, SNR = {SNR_dB if SNR_dB is not None else "sem ruido"}, {N_tiros} tiro(s), {cpu_count()} nucleos', flush=True)
    with Pool(cpu_count()) as pool:
        for tiro in range(1, N_tiros + 1):
            sem = [SEMENTE, tiro]                                # ruido nos SENSORES; o atraso-e-soma ja promedia o ruido entre sensores
            rc = pool.map(canais_da_coluna, [(k, P_sens if P_sens.ndim == 3 else P_sens[k], W_sens[k], p, dx_sens, Ts, q_off, nt, SNR_dB, sem + [k])
                                             for k in range(n_col)])
            rc.sort(key=lambda r: r[0])
            Pn = np.array([r[1] for r in rc]); Wn = np.array([r[2] for r in rc])      # (n_col, n_p, nt)
            if fd and SUAVIZ_LATERAL > 0:
                Wn = gaussian_filter1d(Wn, SUAVIZ_LATERAL, axis=0, mode='nearest')
            r1 = pool.map(peeling_coluna, [(k, Pn[k], Wn[k], p, ni) for k in range(n_col)])
            r1.sort(key=lambda r: r[0])
            Zall = np.array([r[1] for r in r1])                 # (n_col, n_p, ni)
            if fd and REPARO_THR is not None:
                Zall = repara(Zall, REPARO_THR, REPARO_TAM)
            if fd and SEPARACAO == 'obliquo':
                cc, rr = separa_suave(Zall, p, n_it, SUAV_C); res = [(k, Zall[k, 0], cc[k], rr[k]) for k in range(n_col)]
            elif fd and SEPARACAO == 'petro':
                res = []
                for k in range(n_col):
                    Z0_ = Zall[k, 0]; c_ = np.clip((Z0_ / A_RHO) ** (1.0 / (1.0 + B_RHO)), C_MIN, C_MAX); c_ = np.where(Z0_ < Z_AGUA, C_AGUA, c_)
                    res.append((k, Z0_, c_, Z0_ / c_))
            else:
                res = pool.map(separa_coluna, [(k, Zall[k], p, n_it) for k in range(n_col)])
            res.sort(key=lambda r: r[0])
            for k, Z0, c, rho in res:
                C_ac[k] += c; R_ac[k] += rho; Z_ac[k] += Z0
            print(f'tiro {tiro}/{N_tiros} pronto', flush=True)
    res = [(k, Z_ac[k] / N_tiros, C_ac[k] / N_tiros, R_ac[k] / N_tiros) for k in range(n_col)]     # media dos tiros
    NI = Vt.shape[0]

    if not fd:                                                  # (a) Gladwell: camada k = linha k
        Vel = np.zeros((NI, n_col)); Rho = np.zeros((NI, n_col))
        for k, Z0, c, rho in res:
            Vel[:ni, k], Rho[:ni, k] = c, rho
            Vel[ni:, k], Rho[ni:, k] = c[-1], rho[-1]
        for nome, a, b in (('VELOCIDADE', Vel, Vt), ('DENSIDADE', Rho, Rt), ('IMPEDANCIA', Vel * Rho, Vt * Rt)):
            e = 100 * np.abs(a[:ni] - b[:ni]) / b[:ni]
            print(f"{nome}: erro medio {np.nanmean(e):.2e}%  mediano {np.nanmedian(e):.2e}%  maximo {np.nanmax(e):.2e}%")
        mc = modelo_completo(NI, dx); ctx = (mc, X0 + np.arange(n_col) * dx_col) if mc is not None else None
        eixo = [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, NI * dx / 1000, 0]      # camada k = linha k: profundidade = k*dx
        for suf, rec, ref, cmap, rot, tit, fat in (('vel', Vel, Vt, 'jet', 'Velocity (km/s)', 'velocity', 1e3),
                                                    ('rho', Rho, Rt, 'viridis', 'Density (g/cm$^3$)', 'density', 1e3),
                                                    ('imp', Vel * Rho, Vt * Rt, 'magma', 'Impedance (MRayl)', 'impedance', 1e6)):
            mostra(f'{TAG}_interpolado_{suf}.pdf', ref, rec, cmap, rot, tit, eixo, 'Depth (km)', fat, ctx, {'vel': 'velocity', 'rho': 'density', 'imp': 'impedance'}[suf])
        escreve_resumo()
        print("Pronto!")
        raise SystemExit

    # ---------------- (b) FD / Riccati (canais com dt_rec) ----------------
    dt_rec = float(dados['dt_rec']); dz = float(dados['dz']); z_reg = int(dados['z_reg'])
    z0 = (z_reg + 1) * dz                                      # profundidade do plano de registro
    Zr = np.array([r[1] for r in res]).T                       # (ni, n_col): Z(tau)
    Zt = np.full((ni, n_col), np.nan); Ct = np.full((ni, n_col), np.nan); Rl = np.full((ni, n_col), np.nan)
    for k in range(n_col):
        cl, rl = camadas_verdadeiras(Vt[z_reg + 1:, k], Rt[z_reg + 1:, k], dz, dt_rec)
        n = min(ni, len(cl)); Zt[:n, k] = (cl * rl)[:n]; Ct[:n, k] = cl[:n]; Rl[:n, k] = rl[:n]
    Zr[~np.isfinite(Zt)] = np.nan
    err = 100 * np.abs(Zr / Zt - 1)
    print(f"\nZ(tau), canal p = 0: erro relativo contra o modelo verdadeiro reamostrado na rede de tempo ({n_col} colunas, {ni} camadas de {dt_rec*1e3:g} ms)")
    print(f"   medio {np.nanmean(err):.2f}%   mediano {np.nanmedian(err):.2f}%   percentil 90: {np.nanpercentile(err, 90):.2f}%")
    c_ = np.array([r[2] for r in res]).T; ro_ = np.array([r[3] for r in res]).T
    ec, er = 100 * np.abs(c_ / Ct - 1), 100 * np.abs(ro_ / Rl - 1)
    print(f"c e rho na rede de tempo:  c: medio {np.nanmean(ec):5.1f}% mediano {np.nanmedian(ec):5.1f}%   rho: medio {np.nanmean(er):5.1f}% mediano {np.nanmedian(er):5.1f}%")
    figura(f'{TAG}_imp_tau.pdf', Zt, Zr, 'magma', 'Impedance (MRayl)', 'impedance (time domain)',
           [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, 2 * ni * dt_rec, 0], 'Two-way time (s)', 1e6)

    # ---- conversao tau -> profundidade (com o c recuperado: z_{k+1} = z_k + c_k dt) ----
    z_lin = (np.arange(NI) + 0.5) * dz
    Vel = np.full((NI, n_col), np.nan); Rho = np.full((NI, n_col), np.nan); Zd = np.full((NI, n_col), np.nan)
    for k, Z0, c, rho in res:
        zc = z_de_tau(c, z0, dt_rec)
        ok = (z_lin >= zc[0]) & (z_lin < zc[-1])
        ik = np.clip(np.searchsorted(zc, z_lin[ok], side='right') - 1, 0, ni - 1)
        Zd[ok, k], Vel[ok, k], Rho[ok, k] = Z0[ik], c[ik], rho[ik]
    eixo = [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, NI * dx / 1000, 0]
    mc = modelo_completo(NI, dz); ctx = (mc, X0 + np.arange(n_col) * dx_col) if mc is not None else None
    mostra(f'{TAG}_mq_interpolado_imp.pdf', Vt * Rt, Zd, 'magma', 'Impedance (MRayl)', 'impedance', eixo, 'Depth (km)', 1e6, ctx, 'impedance')
    mostra(f'{TAG}_mq_interpolado_vel.pdf', Vt, Vel, 'jet', 'Velocity (km/s)', 'velocity', eixo, 'Depth (km)', 1e3, ctx, 'velocity')
    mostra(f'{TAG}_mq_interpolado_rho.pdf', Rt, Rho, 'viridis', 'Density (g/cm$^3$)', 'density', eixo, 'Depth (km)', 1e3, ctx, 'density')
    escreve_resumo()
    print("Pronto!")