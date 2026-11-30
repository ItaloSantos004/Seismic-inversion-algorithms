import os, sys, time
T_INI = time.time()
import numpy as np
from multiprocessing import Pool, cpu_count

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
# Uso:  python fwi_inversao.py [dados.npz]     (variaveis de ambiente opcionais: MAT=<marmousi.mat>, F1, F2, DTAU_F, TT, SIGREF=<m>, 0 desliga; padrao = sigx do .npz; RMAX (padrao 8), SUAVX (padrao 1.5 perfil; 0 desliga))
# ---------------------------------------------------------------------------------------------
ARQUIVO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('ARQ', '01_dados_61x300_s400_fino.npz')
_base = os.path.splitext(os.path.basename(ARQUIVO))[0]
TAG = os.environ.get('TAG', '02_lp_' + (_base[len('01_dados_'):] if _base.startswith('01_dados_') else _base))   # prefixo de TODOS os arquivos de saida desta etapa
ARQ_MAT = os.environ.get('MAT', 'marmousi_matrizes.mat'); SIG_MAT, NI_MAT = 3.0, 2800
F1, F2 = float(os.environ.get('F1', 35)), float(os.environ.get('F2', 50))        # taper: 1 ate F1, cosseno ate 0 em F2 (Hz)
DTAU_F = float(os.environ.get('DTAU_F', 2.25e-3))                                 # passo (uma via) do reticulado de inversao
TT = float(os.environ.get('TT', 3.6))                                             # tempo duplo maximo invertido (s)
SIGREF = os.environ.get('SIGREF')
EPS2 = 1e-8; Z_LIM = (2e5, 6e7); RMAX = float(os.environ.get('RMAX', 8.0)); SUAVX = float(os.environ.get('SUAVX', 1.5)); FIGS = int(os.environ.get('FIGS', 1))   # FIGS=1: gera tambem *_vel.pdf, *_rho.pdf e *_imp_suav.pdf (padrao: so *_imp.pdf)   # RMAX: limite de |W/P| em unidades de 1/Z0 (0 desliga)
C_MAX, C_MIN = 5100.0, 1000.0; RHO_LIM = (900.0, 3000.0)
GARDNER_A, GARDNER_B = 281.0, 0.265; AGUA_Z, AGUA_C = 2.0e6, 1500.0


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
    if qual == 'impedance' and SIG_M > 0 and FIGS:
        sup = suaviza_x(Vf * Rf, SIG_M / dxc)[:, j0:j0 + len(xf)]
        figura(arq.replace('.pdf', '_suav.pdf'), sup, recf, cmap, rot, tit + f' (smoothed, sigma_x = {SIG_M/1000:.1f} km)', ext, ylab, fator, ' [grade completa, vs suavizado]',
               ttrue=f'True impedance, laterally smoothed (Gaussian, $\\sigma_x$ = {SIG_M/1000:.1f} km)')


if __name__ == '__main__':
    d = np.load(ARQUIVO); P_sens, W_sens = d['P_sens'], d['W_sens']
    Vt, Rt, dx_col = d['Vp_real'], d['Rho_real'], float(d['dx_col']); dx = float(d['dx']); dz = float(d['dz']); z_reg = int(d['z_reg'])
    Ts = float(d['Ts']); N = int(d['N_sens']); X0 = float(d['x0']); Nf = int(d['Nf']); alinhado = bool(d['tempo_alinhado']) if 'tempo_alinhado' in d.files else False
    n_col = W_sens.shape[0]; NI = Vt.shape[0]
    SIG_M = float(SIGREF) if SIGREF is not None else (float(d['sigx']) if 'sigx' in d.files else 0.0)
    print(f'{n_col} perfis, registro de {W_sens.shape[2]*Ts:.1f} s, {N} sensores, canal k = 0, taper {F1:g}-{F2:g} Hz, reticulado {DTAU_F*1e3:g} ms, tempo duplo ate {TT:g} s', flush=True)
    print(f'Usando {cpu_count()} nucleos', flush=True)
    with Pool(cpu_count()) as pool:
        res = []; t0_ = time.time()
        for i, r in enumerate(pool.imap_unordered(perfil, [(k, P_sens[k], W_sens[k], Ts, Nf, alinhado) for k in range(n_col)])):
            res.append(r); print(f'perfil {i+1}/{n_col} invertido (coluna {r[0]}, x = {X0 + r[0] * dx_col:.0f} m) | {(time.time()-t0_)/60:.1f} min | faltam ~{(time.time()-t0_)/(i+1)*(n_col-i-1)/60:.1f} min', flush=True)
    res.sort(key=lambda r: r[0]); ni = len(res[0][1]); Zr = np.array([r[1] for r in res]).T
    if SUAVX > 0 and n_col >= 5 and dx_col <= 100:      # filtro lateral leve em log Z (sigma em perfis), bem menor que o borrado lateral da iluminacao
        from scipy.ndimage import gaussian_filter1d
        Zr = np.exp(gaussian_filter1d(np.log(Zr), SUAVX, axis=1, mode='nearest')); res = [(r[0], Zr[:, i].copy(), r[2]) for i, r in enumerate(res)]
        print(f'filtro lateral: gaussiano em x, sigma = {SUAVX:g} perfil ({SUAVX*dx_col:.0f} m); SUAVX=0 desliga')
    Zt = np.full((ni, n_col), np.nan); Ct = np.full((ni, n_col), np.nan); Rl = np.full((ni, n_col), np.nan)
    for k in range(n_col):
        cl, rl = camadas_verdadeiras(Vt[z_reg + 1:, k], Rt[z_reg + 1:, k], dz, DTAU_F); n = min(ni, len(cl))
        Zt[:n, k] = (cl * rl)[:n]; Ct[:n, k] = cl[:n]; Rl[:n, k] = rl[:n]
    Zr[~np.isfinite(Zt)] = np.nan; err = 100 * np.abs(Zr / Zt - 1)
    print(f'\nZ(tau), incidencia normal: erro relativo ({n_col} perfis, {ni} camadas de {DTAU_F*1e3:g} ms): medio {np.nanmean(err):.3f}%  mediano {np.nanmedian(err):.3f}%  p90 {np.nanpercentile(err, 90):.3f}%')
    RESUMO.append(('Z(tau) [rede de tempo]', np.nanmean(err), np.nanmedian(err), np.nanmax(err)))
    mc = modelo_completo(NI, dz); ctx = (mc, X0 + np.arange(n_col) * dx_col) if mc is not None else None
    if SIG_M > 0:
        if mc is not None:      # suaviza no modelo COMPLETO (colunas a cada dx_col), nao so nos perfis rodados
            Vf_, Rf_, dxc_ = mc; pas = max(1, int(round(dx_col / dxc_))); jc = np.arange(0, Vf_.shape[1], pas); Zf = np.full((ni, len(jc)), np.nan)
            for q, j in enumerate(jc):
                cl, rl = camadas_verdadeiras(Vf_[z_reg + 1:, j].astype(float), Rf_[z_reg + 1:, j].astype(float), dz, DTAU_F); n = min(ni, len(cl)); Zf[:n, q] = (cl * rl)[:n]
            Zs = suaviza_x(Zf, SIG_M / (pas * dxc_))[:, np.clip(np.rint((X0 + np.arange(n_col) * dx_col) / (pas * dxc_)).astype(int), 0, len(jc) - 1)]
        else: Zs = suaviza_x(Zt, SIG_M / dx_col)
        es = 100 * np.abs(Zr / Zs - 1)
        print(f'Z(tau) vs verdadeiro suavizado lateralmente (sigma = {SIG_M:.0f} m): medio {np.nanmean(es):.3f}%  mediano {np.nanmedian(es):.3f}%  p90 {np.nanpercentile(es, 90):.3f}%')
        RESUMO.append(('Z(tau) [suavizado]', np.nanmean(es), np.nanmedian(es), np.nanmax(es)))
    z_lin = (np.arange(NI) + 0.5) * dz; z0 = (z_reg + 1) * dz
    Vel = np.full((NI, n_col), np.nan); Rho = np.full((NI, n_col), np.nan); Zd = np.full((NI, n_col), np.nan)
    for k, Z, Z0 in res:
        c, rho = separa_petro_agua(Z); zc = z0 + np.concatenate([[0.0], np.cumsum(c * DTAU_F)])
        ok = (z_lin >= zc[0]) & (z_lin < zc[-1]); ik = np.clip(np.searchsorted(zc, z_lin[ok], side='right') - 1, 0, ni - 1)
        Zd[ok, k], Vel[ok, k], Rho[ok, k] = Z[ik], c[ik], rho[ik]
    np.savez(f'{TAG}_modelo.npz', Zd=Zd, Vel=Vel, Rho=Rho, x0=X0, dx_col=dx_col, dz=dz, Z_tau=Zr, dtau=DTAU_F)   # modelo inicial para a FWI (fwi.py)
    print(f'modelo salvo: {TAG}_modelo.npz (entrada da FWI)')
    eixo = [X0 / 1000, (X0 + (n_col - 1) * dx_col) / 1000, NI * dz / 1000, 0]
    mostra(f'{TAG}_imp.pdf', Vt * Rt, Zd, 'magma', 'Impedance (MRayl)', 'impedance', eixo, 'Depth (km)', 1e6, ctx, 'impedance')
    if FIGS: mostra(f'{TAG}_vel.pdf', Vt, Vel, 'jet', 'Velocity (km/s)', 'velocity', eixo, 'Depth (km)', 1e3, ctx, 'velocity')
    if FIGS: mostra(f'{TAG}_rho.pdf', Rt, Rho, 'viridis', 'Density (g/cm$^3$)', 'density', eixo, 'Depth (km)', 1e3, ctx, 'density')
    with open(f'{TAG}_erros.txt', 'w') as f:
        f.write(f'Dados: {ARQUIVO}   canal k = 0   taper {F1:g}-{F2:g} Hz   reticulado {DTAU_F*1e3:g} ms\nErro relativo (%) = 100*|reconstruido - verdadeiro|/verdadeiro\n\n')
        f.write(f"{'grandeza':52s}{'medio':>12s}{'mediano':>12s}{'maximo':>12s}\n")
        for nome, m, md, mx in RESUMO: f.write(f'{nome:52s}{m:12.4g}{md:12.4g}{mx:12.4g}\n')
    print('resumo:', f'{TAG}_erros.txt'); print(f'Pronto! Layer peeling levou {(time.time()-T_INI)/60:.1f} min no total')