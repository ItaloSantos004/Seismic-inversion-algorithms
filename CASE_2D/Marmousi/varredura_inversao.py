# =====================================================================================================================================
# VARREDURA DE PARAMETROS - INVERSAO.   Rode:   python inversao_varredura.py        (inverte TODOS os varredura/dados_fd2d_N*_dx*_s*.npz que o gera_varredura.py criou; combinacoes nao geradas simplesmente nao aparecem)
#                                           python inversao_varredura.py varredura/dados_fd2d_N31_dx600_s600.npz     (so um, ou varios, arquivo)
# Este arquivo fica na pasta do projeto (ao lado do marmousi_matrizes.mat); entradas e TODAS as saidas ficam na pasta varredura/.
# E' a inversao ORIGINAL (dados_fd2d_inversao.py: canal k = 0, layer peeling de Gladwell/Goupillaud, mesmos parametros) aplicada a cada arquivo; ela so recebe o arquivo (sensores, espacamento, sigma da fonte,
# passo dos perfis, meio verdadeiro... estao no proprio .npz). Para CADA arquivo salva, em varredura/:
#     dados_fd2d_N<N>_dx<DX>_s<SIGMA>_Ztau.pdf    Z(tau) VERDADEIRO | Z(tau) RECONSTRUIDO | ERRO relativo de Z(tau)        (rede de tempo de percurso; nao depende de c nem de rho)
#     dados_fd2d_N<N>_dx<DX>_s<SIGMA>_Zprof.pdf   Z VERDADEIRO | Z RECONSTRUIDO | ERRO relativo, em PROFUNDIDADE            (tau -> z usa c de Gardner so na conversao do eixo)
#     dados_fd2d_N<N>_dx<DX>_s<SIGMA>_erros.txt   erros (medio, mediano, maximo)
# No fim junta tudo em varredura/:
#     resumo_varredura.txt / .csv                 todas as configuracoes, ordenadas pelo erro de Z(tau), com Z(tau), Z em profundidade e Z(tau) vs verdadeiro suavizado
#     graf_Ztau_*.png  e  graf_Zprof_*.png        (um conjunto para o erro de Z(tau), outro para o de Z em profundidade):  _erro_vs_sensores | _erro_vs_espacamento | _erro_vs_sigma | _erro_vs_abertura | _mapa | _ranking
# Retomavel: arquivo cujo *_erros.txt ja existe e' pulado (apague-o para refazer). Reunir so o resumo e os graficos, sem inverter:   SO_RESUMO=1 python inversao_varredura.py
# Obs.: a comparacao entre configuracoes deve usar o erro contra o Z verdadeiro; o erro contra o Z suavizado (sigma da PROPRIA fonte) nao e' comparavel entre sigmas diferentes.
# =====================================================================================================================================
import os, sys, time
import numpy as np
from multiprocessing import Pool, cpu_count
import glob, re
FIG_SUAV = int(os.environ.get('FIG_SUAV', 0)); SO_RESUMO = int(os.environ.get('SO_RESUMO', 0)); PASTA = 'varredura'

# ---------------------------------------------------------------------------------------------
# INVERSAO da impedancia Z(tau) = rho c pela INCIDENCIA NORMAL (canal p = 0, numero de onda k = 0) -- layer peeling de Gladwell/Goupillaud.
# Entrada: .npz do gerador (P_sens, W_sens com forma (n_perfis, N, ns); fonte gaussiana no centro de uma janela de N sensores).
# Passos, por perfil:
#   1) canal k = 0: DFT em x sobre os N sensores (k = 0 e a media dos sensores; exato, p = 0 para toda frequencia)
#   2) razao R(f) = FFT(W)/FFT(P) regularizada  ->  o pulso da fonte sai (nao se usa a fonte conhecida)
#   3) FD: P e W simultaneos, o reticulado poe W uma amostra depois do impulso  ->  R * exp(-i w Ts)  (flag tempo_alinhado do .npz)
#   4) taper em frequencia [F1, F2] (a fonte so tem banda ate ~50 Hz; a borda de Nyquist e a mais contaminada)
#   5) resposta ao impulso num reticulado MAIS FINO (passo DTAU_F = 2,25 ms), com a parte instantanea (Z_0) separada e posta como delta exato:
#          h = IFFT[ R - 1/Z0 ] + delta/Z0,   Z0 = (soma do taper) / Re(soma de R)   ->   peeling  ->  Z(tau)
#   6) separacao c/rho (secundaria): petrofisica Gardner (rho = A c^B) + regra da agua (Z0 < 2 MRayl: c = 1500)
#   7) tau -> profundidade (z_{k+1} = z_k + c_k dtau), interpolacao em x e comparacao com o Marmousi suavizado (figuras e *_erros.txt)
#   8) referencia 2: o k = 0 mede uma media lateral (nucleo gaussiano de largura ~ SIGX da fonte); Z verdadeiro e tambem suavizado em x
#      (media de log Z, sigma = SIGREF) e comparado (figura *_imp_suav.pdf e linhas '[suavizado]' em *_erros.txt)
# Uso:  python inversao_k0.py [dados.npz]     (variaveis de ambiente opcionais: MAT=<marmousi.mat>, F1, F2, DTAU_F, TT, SIGREF=<m>, 0 desliga; padrao = sigx do .npz)
# ---------------------------------------------------------------------------------------------
ARQUIVO = TAG = None      # definidos em processa(), um por arquivo
ARQ_MAT = os.environ.get('MAT', 'marmousi_matrizes.mat'); SIG_MAT, NI_MAT = 3.0, 2800
F1, F2 = float(os.environ.get('F1', 35)), float(os.environ.get('F2', 50))        # taper: 1 ate F1, cosseno ate 0 em F2 (Hz)
DTAU_F = float(os.environ.get('DTAU_F', 2.25e-3))                                 # passo (uma via) do reticulado de inversao
TT = float(os.environ.get('TT', 3.6))                                             # tempo duplo maximo invertido (s)
SIGREF = os.environ.get('SIGREF')
EPS2 = 1e-8; Z_LIM = (2e5, 6e7); RMAX = float(os.environ.get('RMAX', 8.0))   # RMAX: limite de |W/P| em unidades de 1/Z0 (0 desliga)
C_MAX, C_MIN = 5100.0, 1000.0; RHO_LIM = (900.0, 3000.0)
GARDNER_A, GARDNER_B = 484.5, 0.193;  # ajuste log-log no Marmousi suavizado (antes 281, 0.265)
AGUA_Z, AGUA_C = 2.0e6, 1500.0 # AGUA_Z, AGUA_C = 2.0e6, 1500.0


def peeling(P, W, ni, z_lim=None):
    nt = len(P); Pi = np.zeros(nt); Wi = np.zeros(nt); Z = np.zeros(ni); j = np.arange(0, nt - 2, 2)
    Pi[j] = P[j + 2]; Wi[j] = W[j + 2]; Z[0] = Pi[0] / Wi[0]
    if z_lim is not None: Z[0] = np.clip(Z[0], *z_lim) if np.isfinite(Z[0]) else z_lim[0]
    for i in range(1, ni):
        j = np.arange(i, nt - i, 2)
        a = Wi[j - 1] + Wi[j + 1]; b = Wi[j - 1] - Wi[j + 1]; cc = Pi[j - 1] + Pi[j + 1]; d = Pi[j - 1] - Pi[j + 1]
        Wn = np.zeros(nt); Pn = np.zeros(nt); Wn[j] = 0.5 * (a + d / Z[i - 1]); Pn[j] = 0.5 * (Z[i - 1] * b + cc)
        Wi, Pi = Wn, Pn; Z[i] = Pi[i] / Wi[i]
        if z_lim is not None: Z[i] = np.clip(Z[i], *z_lim) if (np.isfinite(Z[i]) and Wi[i] != 0) else Z[i - 1]
    return Z


def taper(f, f1, f2):
    w = np.zeros_like(f); w[f <= f1] = 1; m = (f > f1) & (f < f2); w[m] = 0.5 * (1 + np.cos(np.pi * (f[m] - f1) / (f2 - f1))); return w


def inverte_k0(P, W, Ts, Nf, alinhado):
    """P, W: series no tempo (canal k = 0), passo Ts.  Retorna Z(tau) em camadas de DTAU_F (uma via) e Z0."""
    f = np.fft.rfftfreq(Nf, Ts); FP = np.fft.rfft(P, Nf); FW = np.fft.rfft(W, Nf)
    R = FW * np.conj(FP) / (np.abs(FP) ** 2 + EPS2 * np.abs(FP).max() ** 2); w = taper(f, F1, F2)
    if RMAX > 0:        # limite fisico: |Y| = |W/P| <= RMAX/Z0 (contraste de impedancia finito); corta picos espurios onde P tem entalhe
        mb = (w > 0.5) & (f > 2); Rr = np.median(np.real(R[mb])); mag = np.abs(R); R = np.where(mag > RMAX * Rr, R * (RMAX * Rr / np.maximum(mag, 1e-300)), R)
    Tsf = 2 * DTAU_F; Nff = int(round(Nf * Ts / Tsf)); ff = np.fft.rfftfreq(Nff, Tsf); nb = min(len(f), len(ff))
    Rp = np.zeros(len(ff), complex); wp = np.zeros(len(ff)); Rp[:nb] = (R * w)[:nb]; wp[:nb] = w[:nb]
    fase = np.exp(-2j * np.pi * ff * Tsf)                      # convencao do reticulado: W uma amostra (fina) depois do impulso
    Rs = Rp * fase if alinhado else Rp; ws = wp * fase
    Z0 = np.sum(wp) / np.real(np.sum(Rp))                       # valor em t = 0 da resposta de banda limitada
    ns = int(round(TT / Tsf)); nt = 2 * ns + 4; L = nt // 2
    hr = np.fft.irfft(Rs - ws / Z0, Nff)[:L]; hr[1] += 1.0 / Z0
    Pp = np.zeros(nt); Wp = np.zeros(nt); Pp[2] = 1.0; Wp[0:2 * L:2] = hr
    return peeling(Pp, Wp, L - 6, Z_LIM), Z0


def perfil(args):
    k, SP, SW, Ts, Nf, alinhado = args
    P0 = SP.astype(np.float64).mean(axis=0); W0 = SW.astype(np.float64).mean(axis=0)       # canal k = 0 (DFT em x)
    Z, Z0 = inverte_k0(P0, W0, Ts, Nf, alinhado); return k, Z, Z0


def camadas_verdadeiras(c, rho, dz, dtau):
    tb = np.concatenate([[0.0], np.cumsum(dz / c)]); zb = np.arange(len(c) + 1) * dz
    K = int(np.floor(tb[-1] / dtau)); zk = np.interp(np.arange(K + 1) * dtau, tb, zb)
    Rb = np.concatenate([[0.0], np.cumsum(rho * dz)]); h = np.diff(zk)
    return h / dtau, np.diff(np.interp(zk, zb, Rb)) / h


def separa_petro_agua(Z):
    c = np.clip((Z / GARDNER_A) ** (1.0 / (1.0 + GARDNER_B)), C_MIN, C_MAX); rho = GARDNER_A * c ** GARDNER_B
    agua = Z < AGUA_Z; return np.where(agua, AGUA_C, c), np.where(agua, Z / AGUA_C, rho)


def modelo_completo(nrows, dx_prof):
    if not os.path.exists(ARQ_MAT): print('sem modelo completo: figuras so nos perfis'); return None
    import scipy.io as sio
    from scipy.ndimage import gaussian_filter
    d = sio.loadmat(ARQ_MAT); dxm = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25; dec = max(1, int(round(dx_prof / dxm)))
    V = gaussian_filter(np.asarray(d['Vp'], float), sigma=SIG_MAT)[:NI_MAT][::dec, ::dec][:nrows].astype(np.float32)
    R = gaussian_filter(np.asarray(d['Rho'], float), sigma=SIG_MAT)[:NI_MAT][::dec, ::dec][:nrows].astype(np.float32)
    return V, R, dxm * dec


def suaviza_x(A, sig_cols):
    """media gaussiana em x de log A (ignora NaN, renormaliza nas bordas)"""
    from scipy.ndimage import gaussian_filter1d
    L = np.log(np.where(np.isfinite(A) & (A > 0), A, np.nan)); m = np.isfinite(L)
    num = gaussian_filter1d(np.where(m, L, 0.0), sig_cols, axis=1, mode='constant', truncate=4.0)
    den = gaussian_filter1d(m.astype(float), sig_cols, axis=1, mode='constant', truncate=4.0)
    out = np.exp(num / np.maximum(den, 1e-12)); out[~m] = np.nan; return out


def interpola_x(A, xp, xf):
    from scipy.interpolate import interp1d
    B = np.array(A, float); ruim = ~np.isfinite(B)
    if ruim.any():
        m = np.nanmean(np.where(ruim, np.nan, B), axis=1, keepdims=True); B = np.where(ruim, np.where(np.isfinite(m), m, 0.0), B)
    out = interp1d(xp, B, kind='cubic' if len(xp) >= 4 else 'linear', axis=1)(xf).astype(np.float32)
    if ruim.any():
        perto = np.clip(np.rint(xf / (xp[1] - xp[0])).astype(int), 0, len(xp) - 1); out[ruim[:, perto]] = np.nan
    return out


RESUMO = []; SIG_M = 0.0


def figura(arq, ref, rec, cmap, rot, tit, eixo, ylab, fator, grupo, ttrue=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    e = 100 * np.abs(rec - ref) / np.abs(ref); vmin, vmax = np.nanmin(ref) / fator, np.nanmax(ref) / fator
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    for a_, img, t_, kw, lab in (
            (ax[0], ref / fator, ttrue or f'True {tit}', dict(cmap=cmap, vmin=vmin, vmax=vmax), rot),
            (ax[1], rec / fator, f'Reconstructed {tit.split(" (")[0]}', dict(cmap=cmap, vmin=vmin, vmax=vmax), rot),
            (ax[2], e, f'Relative error of {tit}  (mean {np.nanmean(e):.2f}%, median {np.nanmedian(e):.2f}%)', dict(cmap='jet', vmin=0, vmax=100), 'Relative error (%)')):
        h = a_.imshow(img, aspect='auto', extent=eixo, interpolation='nearest', **kw)
        a_.set_title(t_, fontsize=11); a_.set_ylabel(ylab); fig.colorbar(h, ax=a_, label=lab, pad=0.02)
    ax[-1].set_xlabel('Horizontal distance (km)'); fig.tight_layout(); fig.savefig(arq, bbox_inches='tight'); plt.close(fig)
    RESUMO.append((tit + grupo, np.nanmean(e), np.nanmedian(e), np.nanmax(e))); print('figura:', arq)


def mostra(arq, ref, rec, cmap, rot, tit, eixo, ylab, fator, ctx, qual):
    if ctx is None: figura(arq, ref, rec, cmap, rot, tit, eixo, ylab, fator, ' [perfis]'); return
    (Vf, Rf, dxc), xp = ctx
    e = 100 * np.abs(rec - ref) / np.abs(ref); RESUMO.append((tit + ' [perfis]', np.nanmean(e), np.nanmedian(e), np.nanmax(e)))
    xf = np.arange(Vf.shape[1]) * dxc; xf = xf[(xf >= xp[0] - 1e-6) & (xf <= xp[-1] + 1e-6)]
    j0 = int(round(xp[0] / dxc)); reff = {'velocity': Vf, 'density': Rf, 'impedance': Vf * Rf}[qual][:, j0:j0 + len(xf)]
    recf = interpola_x(rec, xp, xf)
    ext = [xp[0] / 1000, (xp[0] + xf[-1] - xf[0]) / 1000, eixo[2], 0]
    figura(arq, reff, recf, cmap, rot, tit, ext, ylab, fator, ' [grade completa, interpolado]')
    if qual == 'impedance' and SIG_M > 0 and FIG_SUAV:
        sup = suaviza_x(Vf * Rf, SIG_M / dxc)[:, j0:j0 + len(xf)]
        figura(arq.replace('.pdf', '_suav.pdf'), sup, recf, cmap, rot, tit + f' (smoothed, sigma_x = {SIG_M/1000:.1f} km)', ext, ylab, fator, ' [grade completa, vs suavizado]',
               ttrue=f'True impedance, laterally smoothed (Gaussian, $\\sigma_x$ = {SIG_M/1000:.1f} km)')


LINHAS = {'Z(tau) [rede de tempo]': 'ztau', 'Z(tau) [suavizado]': 'zsuav', 'impedance [grade completa, interpolado]': 'prof'}
_MC = {}


def le_erros(tag):
    f = tag + '_erros.txt'
    if not os.path.exists(f): return None
    out = {}
    for l in open(f):
        for nome, k in LINHAS.items():
            if l.startswith(nome):
                v = l[len(nome):].split()
                if len(v) >= 3: out[k] = tuple(float(x) for x in v[:3])
    return out if 'ztau' in out else None


def infos(arq):
    m = re.match(r'dados_fd2d_N(\d+)_dx([\dp]+)_s([\dp]+)\.npz', os.path.basename(arq)); return int(m[1]), float(m[2].replace('p', '.')), float(m[3].replace('p', '.'))


def figura_tau(arq, Zt, Zr, X0, dx_col, ni):
    """Z(tau) verdadeiro, reconstruido e erro relativo, na rede de tempo de percurso (uma via)"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n_col = Zt.shape[1]; e = 100 * np.abs(Zr - Zt) / np.abs(Zt); ext = [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, ni * DTAU_F, 0]; vmin, vmax = np.nanmin(Zt) / 1e6, np.nanmax(Zt) / 1e6
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    for a_, img, t_, kw, lab in ((ax[0], Zt / 1e6, 'True impedance Z($\\tau$)', dict(cmap='magma', vmin=vmin, vmax=vmax), 'Impedance (MRayl)'), (ax[1], Zr / 1e6, 'Reconstructed impedance Z($\\tau$)', dict(cmap='magma', vmin=vmin, vmax=vmax), 'Impedance (MRayl)'),
                                 (ax[2], e, f'Relative error of Z($\\tau$)  (mean {np.nanmean(e):.2f}%, median {np.nanmedian(e):.2f}%)', dict(cmap='jet', vmin=0, vmax=100), 'Relative error (%)')):
        h = a_.imshow(img, aspect='auto', extent=ext, interpolation='nearest', **kw); a_.set_title(t_, fontsize=11); a_.set_ylabel('One-way travel time $\\tau$ (s)'); fig.colorbar(h, ax=a_, label=lab, pad=0.02)
    ax[-1].set_xlabel('Horizontal distance (km)'); fig.tight_layout(); fig.savefig(arq, bbox_inches='tight'); plt.close(fig); print('figura:', arq)


def processa(arquivo):
    """layer peeling de UM arquivo (o corpo e' o do dados_fd2d_inversao.py original); so a figura de impedancia"""
    global ARQUIVO, TAG, SIG_M
    ARQUIVO = arquivo; TAG = os.path.splitext(arquivo)[0]; RESUMO.clear()
    d = np.load(ARQUIVO); P_sens, W_sens = d['P_sens'], d['W_sens']
    Vt, Rt, dx_col = d['Vp_real'], d['Rho_real'], float(d['dx_col']); dx = float(d['dx']); dz = float(d['dz']); z_reg = int(d['z_reg'])
    Ts = float(d['Ts']); N = int(d['N_sens']); X0 = float(d['x0']); Nf = int(d['Nf']); alinhado = bool(d['tempo_alinhado']) if 'tempo_alinhado' in d.files else False
    n_col = W_sens.shape[0]; NI = Vt.shape[0]; dx_base = float(d['dx_col_base']) if 'dx_col_base' in d.files else dx_col
    SIG_M = float(SIGREF) if SIGREF is not None else (float(d['sigx']) if 'sigx' in d.files else 0.0)
    print(f'{n_col} perfis, registro de {W_sens.shape[2]*Ts:.1f} s, {N} sensores a {float(d["dx_sens"]):g} m, fonte sigma {SIG_M:g} m, canal k = 0, taper {F1:g}-{F2:g} Hz, reticulado {DTAU_F*1e3:g} ms, tempo duplo ate {TT:g} s', flush=True)
    with Pool(cpu_count()) as pool:
        res = []; t0_ = time.time()
        for i, r in enumerate(pool.imap_unordered(perfil, [(k, P_sens[k], W_sens[k], Ts, Nf, alinhado) for k in range(n_col)])):
            res.append(r)
            if (i + 1) % 50 == 0 or i + 1 == n_col: print(f'   perfil {i+1}/{n_col} invertido | {(time.time()-t0_)/60:.1f} min', flush=True)
    res.sort(key=lambda r: r[0]); ni = len(res[0][1]); Zr = np.array([r[1] for r in res]).T
    Zt = np.full((ni, n_col), np.nan)
    for k in range(n_col):
        cl, rl = camadas_verdadeiras(Vt[z_reg + 1:, k], Rt[z_reg + 1:, k], dz, DTAU_F); n = min(ni, len(cl)); Zt[:n, k] = (cl * rl)[:n]
    Zr[~np.isfinite(Zt)] = np.nan; err = 100 * np.abs(Zr / Zt - 1)
    print(f'Z(tau), incidencia normal: erro relativo ({n_col} perfis, {ni} camadas de {DTAU_F*1e3:g} ms): medio {np.nanmean(err):.3f}%  mediano {np.nanmedian(err):.3f}%  p90 {np.nanpercentile(err, 90):.3f}%')
    RESUMO.append(('Z(tau) [rede de tempo]', np.nanmean(err), np.nanmedian(err), np.nanmax(err)))
    if (NI, dz) not in _MC: _MC[(NI, dz)] = modelo_completo(NI, dz)
    mc = _MC[(NI, dz)]; ctx = (mc, X0 + np.arange(n_col) * dx_col) if mc is not None else None
    if SIG_M > 0:
        if mc is not None:      # suaviza no modelo COMPLETO (colunas a cada 50 m), nao so nos perfis rodados
            Vf_, Rf_, dxc_ = mc; pas = max(1, int(round(dx_base / dxc_))); jc = np.arange(0, Vf_.shape[1], pas); Zf = np.full((ni, len(jc)), np.nan)
            for q, j in enumerate(jc):
                cl, rl = camadas_verdadeiras(Vf_[z_reg + 1:, j].astype(float), Rf_[z_reg + 1:, j].astype(float), dz, DTAU_F); n = min(ni, len(cl)); Zf[:n, q] = (cl * rl)[:n]
            Zs = suaviza_x(Zf, SIG_M / (pas * dxc_))[:, np.clip(np.rint((X0 + np.arange(n_col) * dx_col) / (pas * dxc_)).astype(int), 0, len(jc) - 1)]
        else: Zs = suaviza_x(Zt, SIG_M / dx_col)
        es = 100 * np.abs(Zr / Zs - 1)
        print(f'Z(tau) vs verdadeiro suavizado lateralmente (sigma = {SIG_M:.0f} m): medio {np.nanmean(es):.3f}%  mediano {np.nanmedian(es):.3f}%  p90 {np.nanpercentile(es, 90):.3f}%')
        RESUMO.append(('Z(tau) [suavizado]', np.nanmean(es), np.nanmedian(es), np.nanmax(es)))
    z_lin = (np.arange(NI) + 0.5) * dz; z0 = (z_reg + 1) * dz; Zd = np.full((NI, n_col), np.nan)
    for k, Z, Z0 in res:
        c, rho = separa_petro_agua(Z); zc = z0 + np.concatenate([[0.0], np.cumsum(c * DTAU_F)])      # tau -> profundidade (c so entra aqui, na conversao de eixo)
        ok = (z_lin >= zc[0]) & (z_lin < zc[-1]); ik = np.clip(np.searchsorted(zc, z_lin[ok], side='right') - 1, 0, ni - 1); Zd[ok, k] = Z[ik]
    eixo = [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, NI * dz / 1000, 0]
    figura_tau(f'{TAG}_Ztau.pdf', Zt, Zr, X0, dx_col, ni)
    mostra(f'{TAG}_Zprof.pdf', Vt * Rt, Zd, 'magma', 'Impedance (MRayl)', 'impedance', eixo, 'Depth (km)', 1e6, ctx, 'impedance')
    with open(f'{TAG}_erros.txt', 'w') as f:
        f.write(f'Dados: {ARQUIVO}   canal k = 0   taper {F1:g}-{F2:g} Hz   reticulado {DTAU_F*1e3:g} ms\nErro relativo (%) = 100*|reconstruido - verdadeiro|/verdadeiro\n\n')
        f.write(f"{'grandeza':52s}{'medio':>12s}{'mediano':>12s}{'maximo':>12s}\n")
        for nome, m, md, mx in RESUMO: f.write(f'{nome:52s}{m:12.4g}{md:12.4g}{mx:12.4g}\n')


def graficos(lin, chave, nome, pref):
    """erro (media e mediana) em funcao de cada parametro (sensores N, espacamento DX, sigma da fonte, abertura (N-1)*DX), mapa N x DX por sigma e ranking.
    chave: 'ztau' (Z(tau) vs verdadeiro) ou 'prof' (Z em profundidade); pref: prefixo dos arquivos de saida"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    L = [t for t in lin if chave in t[1]]
    if not L: return
    Ns = sorted(set(t[0][0] for t in L)); DXs = sorted(set(t[0][1] for t in L)); SGs = sorted(set(t[0][2] for t in L)); cor = plt.cm.viridis(np.linspace(0.05, 0.9, 8)); get = lambda N, DX, SG, k: next((t[1][chave][k] for t in L if t[0] == (N, DX, SG)), np.nan)
    def painel(arq, paineis, curvas, xs, f, xlab, tit_p, tit_c):
        fig, ax = plt.subplots(2, len(paineis), figsize=(4.3 * len(paineis) + 0.8, 7.2), squeeze=False, sharex=True)
        for j, p in enumerate(paineis):
            for r, (k, rot) in enumerate(((0, f'erro MEDIO de {nome} (%)'), (1, f'erro MEDIANO de {nome} (%)'))):
                for i, c in enumerate(curvas):
                    y = [f(p, c, x, k) for x in xs]
                    if np.isfinite(y).any(): ax[r][j].plot(xs, y, 'o-', color=cor[i % 8], label=f'{tit_c} = {c:g}')
                ax[r][j].set_title(f'{tit_p} = {p:g}', fontsize=10); ax[r][j].grid(alpha=0.3); ax[r][0].set_ylabel(rot); ax[r][j].set_xscale('log'); ax[r][j].minorticks_off(); ax[r][j].set_xticks(xs); ax[r][j].set_xticklabels([f'{x:g}' for x in xs], fontsize=8)
            ax[1][j].set_xlabel(xlab)
        h, l = ax[0][0].get_legend_handles_labels(); ax[0][-1].legend(h, l, fontsize=8, loc='best'); fig.tight_layout(); fig.savefig(f'{PASTA}/{arq}', dpi=130, bbox_inches='tight'); plt.close(fig); print('grafico:', f'{PASTA}/{arq}')
    painel(f'{pref}_erro_vs_sensores.png', SGs, DXs, Ns, lambda p, c, x, k: get(x, c, p, k), 'numero de sensores N', 'fonte sigma (m)', 'espacamento (m)')
    painel(f'{pref}_erro_vs_espacamento.png', SGs, Ns, DXs, lambda p, c, x, k: get(c, x, p, k), 'espacamento entre sensores DX (m)', 'fonte sigma (m)', 'N sensores')
    painel(f'{pref}_erro_vs_sigma.png', DXs, Ns, SGs, lambda p, c, x, k: get(c, p, x, k), 'largura da fonte sigma (m)', 'espacamento (m)', 'N sensores')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for r, k in enumerate((0, 1)):
        for i, SG in enumerate(SGs):
            pts = sorted((((N - 1) * DX / 1000), t[1][chave][k]) for t in L for (N, DX, S) in [t[0]] if S == SG); ax[r].plot([p[0] for p in pts], [p[1] for p in pts], 'o', color=cor[i % 8], label=f'sigma = {SG:g} m', alpha=0.8)
        ax[r].set_xlabel('abertura total (N-1)*DX (km)'); ax[r].set_ylabel(f'erro ' + ('MEDIO' if k == 0 else 'MEDIANO') + f' de {nome} (%)'); ax[r].grid(alpha=0.3)
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f'{PASTA}/{pref}_erro_vs_abertura.png', dpi=130, bbox_inches='tight'); plt.close(fig); print('grafico:', f'{PASTA}/{pref}_erro_vs_abertura.png')
    vals = [t[1][chave][0] for t in L]; vmin, vmax = min(vals), max(vals); fig, ax = plt.subplots(1, len(SGs), figsize=(4.2 * len(SGs) + 1.2, 4.2), squeeze=False, sharey=True)
    for a_, SG in zip(ax[0], SGs):
        M = np.full((len(Ns), len(DXs)), np.nan)
        for (N, DX, S), e in L:
            if S == SG: M[Ns.index(N), DXs.index(DX)] = e[chave][0]
        h = a_.imshow(M, origin='lower', cmap='viridis_r', vmin=vmin, vmax=vmax, aspect='auto'); a_.set_xticks(range(len(DXs)), [f'{x:g}' for x in DXs]); a_.set_yticks(range(len(Ns)), [str(n) for n in Ns]); a_.set_xlabel('espacamento entre sensores (m)'); a_.set_title(f'fonte sigma = {SG:g} m')
        for i in range(len(Ns)):
            for j in range(len(DXs)):
                if np.isfinite(M[i, j]): a_.text(j, i, f'{M[i, j]:.1f}', ha='center', va='center', color='w' if M[i, j] > 0.5 * (vmin + vmax) else 'k', fontsize=8)
    ax[0][0].set_ylabel('numero de sensores'); fig.colorbar(h, ax=ax[0].tolist(), label=f'erro medio de {nome} (%)'); fig.savefig(f'{PASTA}/{pref}_mapa.png', dpi=130, bbox_inches='tight'); plt.close(fig); print('grafico:', f'{PASTA}/{pref}_mapa.png')
    top = sorted(L, key=lambda t: t[1][chave][0])[:20]; fig, ax = plt.subplots(figsize=(8, 0.34 * len(top) + 1.6)); y = np.arange(len(top))
    ax.barh(y, [t[1][chave][0] for t in top], color='tab:blue', alpha=0.8, label='erro medio'); ax.plot([t[1][chave][1] for t in top], y, 'k|', ms=12, mew=2, label='erro mediano')
    ax.set_yticks(y, [f'N={t[0][0]}  DX={t[0][1]:g}  sigma={t[0][2]:g}' for t in top], fontsize=8); ax.invert_yaxis(); ax.set_xlabel(f'erro de {nome} (%)'); ax.set_title(f'melhores configuracoes por {nome}'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='x')
    fig.tight_layout(); fig.savefig(f'{PASTA}/{pref}_ranking.png', dpi=130, bbox_inches='tight'); plt.close(fig); print('grafico:', f'{PASTA}/{pref}_ranking.png')


def resumo(arqs):
    lin = [(infos(a), le_erros(os.path.splitext(a)[0])) for a in arqs]; lin = [t for t in lin if t[1] is not None]
    if not lin: print('nenhuma inversao concluida'); return
    lin.sort(key=lambda t: t[1]['ztau'][0]); nan3 = (np.nan,) * 3
    txt = [f"{'config':>22s} {'abertura':>9s} | {'Z(tau) vs verdade':>19s} | {'Z em profundidade':>19s} | {'Z(tau) vs suavizado(sigma)':>27s}", f"{'N x DX (m)  sigma':>22s} {'(km)':>9s} | {'medio':>9s} {'mediano':>9s} | {'medio':>9s} {'mediano':>9s} | {'medio':>12s} {'mediano':>12s}"]
    csv = ['N,DX_m,sigma_m,abertura_km,ztau_medio,ztau_mediano,zprof_medio,zprof_mediano,zsuav_medio,zsuav_mediano']
    for (N, DX, SG), e in lin:
        z, p, s_ = e['ztau'], e.get('prof', nan3), e.get('zsuav', nan3); ab = (N - 1) * DX / 1000
        txt.append(f'{f"{N} x {DX:g}  s{SG:g}":>22s} {ab:9.1f} | {z[0]:9.2f} {z[1]:9.2f} | {p[0]:9.2f} {p[1]:9.2f} | {s_[0]:12.2f} {s_[1]:12.2f}')
        csv.append(f'{N},{DX:g},{SG:g},{ab:g},{z[0]:.3f},{z[1]:.3f},{p[0]:.3f},{p[1]:.3f},{s_[0]:.3f},{s_[1]:.3f}')
    melhor = lambda chave, k: min((t for t in lin if chave in t[1]), key=lambda t: t[1][chave][k], default=None); fmt = lambda t, chave, k: 'n/d' if t is None else f'N={t[0][0]}, DX={t[0][1]:g} m, sigma={t[0][2]:g} m ({t[1][chave][k]:.2f}%)'
    topo = ['MELHORES CONFIGURACOES (menor erro):'] + [f'  {nm:34s}{fmt(melhor(c, k), c, k)}' for nm, c, k in (('Z(tau), erro medio', 'ztau', 0), ('Z(tau), erro mediano', 'ztau', 1), ('Z em profundidade, erro medio', 'prof', 0), ('Z em profundidade, erro mediano', 'prof', 1))] + ['']
    open(f'{PASTA}/resumo_varredura.txt', 'w').write('\n'.join(topo + txt) + '\n'); open(f'{PASTA}/resumo_varredura.csv', 'w').write('\n'.join(csv) + '\n')
    print('\n' + '\n'.join(topo + txt[:14]) + (f'\n... (+{len(txt)-14} linhas)' if len(txt) > 14 else '') + f'\n\nresumo completo: {PASTA}/resumo_varredura.txt e .csv')
    for chave, nome, pref in (('ztau', 'Z(tau)', 'graf_Ztau'), ('prof', 'Z em profundidade', 'graf_Zprof')):
        try: graficos(lin, chave, nome, pref)
        except Exception as ex: print(f'graficos de {nome} nao gerados:', repr(ex))


if __name__ == '__main__':
    arqs = sys.argv[1:] or sorted(glob.glob(f'{PASTA}/dados_fd2d_N*_dx*_s*.npz'), key=infos)
    arqs = [a for a in arqs if not a.endswith('_snaps.npz')]
    if not arqs: sys.exit(f'nenhum arquivo em {PASTA}/ (rode antes: python gera_varredura.py)')
    print(f'{len(arqs)} arquivos | usando {cpu_count()} nucleos', flush=True); t0 = time.time()
    for n_, a in enumerate(arqs):
        if SO_RESUMO or le_erros(os.path.splitext(a)[0]) is not None: continue
        print(f'\n[{time.strftime("%H:%M:%S")}] ({n_+1}/{len(arqs)}) {a}', flush=True)
        try: processa(a)
        except Exception as ex: print('   ERRO:', repr(ex), flush=True)
    resumo(arqs); print(f'\nPronto! {(time.time()-t0)/60:.1f} min')