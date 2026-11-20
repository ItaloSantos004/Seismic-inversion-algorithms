import sys, time
import numpy as np
from scipy.interpolate import CubicSpline
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# DADOS P, W por DIFERENCAS FINITAS 1D, canal a canal, gravados em SENSORES.
#
# Cada coluna do Marmousi e tratada como meio estratificado e resolvida por DIFERENCAS FINITAS 1D em cada CANAL DE SLOWNESS p constante
# (campo = f(z, t - p x), d/dx = -p d/dt):   P_t = -K_p(z) w_z ,  rho w_t = -P_z ,  K_p = rho c^2 / (1 - p^2 c^2).
# Pressao PRESCRITA no topo (pulso de banda 0..F_MAX), W = velocidade vertical gravada logo abaixo; meio-espaco (Higdon) no fundo.
#
# SENSORES SEM F0.  O canal p e uma onda plana injetada com atraso linear, P(x,t) = pulso(t - p x); o campo em x e a solucao 1D
# atrasada, C_p(t - p x).  Cada sensor x_n = n*DX_SENS grava, para cada canal p_m,   S_n^(m)(t) = C_m(t - p_m x_n)
# (atraso FRACIONARIO: a solucao 1D e avaliada por spline cubica em t - p_m x_n; o sinal e de banda limitada, entao a spline e precisa).
# A inversao empilha os sensores com o atraso contrario (atraso-e-soma) e recupera C_m.  Os canais p_m sao livres (linspace),
# nao ha frequencia de referencia.
# Saida: P_sens (n_p, N_SENS, ns_rec) (pulso, igual em todas as colunas), W_sens (n_col, n_p, N_SENS, ns_rec) float32.
# Uso:  python gera_fd1d_sens.py [marmousi_matrizes.mat]  -> fd1d_sens.npz
# ---------------------------------------------------------------------------------------------
DT_REC, F_MAX, T_TOTAL, C_MAX, DZ, Z_REG = 4.5e-3, 55.0, 4.0, 5100.0, 2.5, 8
N_SENS, DX_SENS, N_P, P_FRAC = 31, 50.0, 15, 0.92     # p_m = linspace(0, P_FRAC/C_MAX, N_P)
CFL = 0.75
N0 = 16                                     # o pulso e centrado em N0*Ts (e nao em Ts): o corte causal em t < 0 cai longe, na cauda da sinc; os dados voltam N0-1 amostras depois
DATUM = True                                # corrige a meia celula entre o plano da fonte e o ponto onde o W e gravado
HIGDON = True                               # condicao absorvente de Higdon (1a ordem) no fundo; com ela PAD pode ser pequeno
PAD = 40 if HIGDON else 700                 # celulas homogeneas abaixo do modelo (sem Higdon: a reflexao do fundo precisa voltar depois de T)


def tabela_pulso(f_max, td, dt_tab, t_max, nb=2, df=0.02):
    """pulso de banda [0, f_max] com borda superior suave, centrado em td e cortado em t < 0 (igual ao FD 2D)"""
    f = np.arange(0.0, f_max + df / 2, df); B = np.ones_like(f)
    for q in range(nb):
        B[-1 - q] = np.sin(np.pi * (q + 1) / (2 * (nb + 1))) ** 2
    t = np.arange(0.0, t_max, dt_tab)
    tab = np.zeros(len(t))
    for a in range(0, len(t), 2000):
        tab[a:a + 2000] = (B[None, :] * np.cos(2 * np.pi * f[None, :] * (t[a:a + 2000, None] - td))).sum(1) * df
    return tab, dt_tab


def simula(args):
    """colunas V, R (n_c, nz) e canais p (n_p): W gravado a cada Ts/4, shape (n_c, n_p, n_out). Todos os canais e colunas juntos."""
    V, R, p, dt, n_raw, nsteps, tab, dt_tab = args
    n_c, nz = V.shape; n_p = len(p)
    Vb = np.pad(V, ((0, 0), (0, PAD)), mode='edge'); Rb = np.pad(R, ((0, 0), (0, PAD)), mode='edge')
    N = nz + PAD
    F = (2.0 / (Rb[:, 1:] + Rb[:, :-1]))[:, None, :]                                    # 1/rho nas faces, (n_c, 1, N-1)
    s2c2 = (p[None, :, None] * Vb[:, None, :]) ** 2
    A = (Rb * Vb ** 2)[:, None, :] / (1.0 - s2c2) * dt * dt / (DZ * DZ)                 # K_p dt^2/dz^2, (n_c, n_p, N)
    P0 = np.zeros((n_c, n_p, N)); P1 = np.zeros_like(P0); P2 = np.zeros_like(P0)
    fz = np.zeros((n_c, n_p, N - 1))
    rho_face = (0.5 * (Rb[:, 0] + Rb[:, 1]))[:, None]
    nu = np.sqrt(A[:, :, -1] / Rb[:, None, -1]); rh = (nu - 1.0) / (nu + 1.0)             # Courant vertical efetivo no fundo e coeficiente de Higdon
    wprev = np.zeros((n_c, n_p)); n_out = nsteps // n_raw + 1
    Wraw = np.zeros((n_c, n_p, n_out)); Praw = np.zeros((n_c, n_p, n_out))
    tp = np.arange(len(tab)) * dt_tab
    for n in range(1, nsteps + 1):
        np.subtract(P1[:, :, 1:], P1[:, :, :-1], out=fz); fz *= F
        P2[:, :, 1:-1] = 2 * P1[:, :, 1:-1] - P0[:, :, 1:-1] + A[:, :, 1:-1] * (fz[:, :, 1:] - fz[:, :, :-1])
        if HIGDON:                                                                         # (d/dt + c_z d/dz) P = 0 no ultimo no: so ondas descendentes saem
            P2[:, :, -1] = P1[:, :, -2] + rh * (P2[:, :, -2] - P1[:, :, -1])
        P2[:, :, 0] = np.interp(n * dt, tp, tab, left=0.0, right=0.0)                  # fonte: pressao prescrita (x = 0)
        wnew = wprev - dt * (P2[:, :, 1] - P2[:, :, 0]) / (DZ * rho_face)
        if n % n_raw == 0:
            Wraw[:, :, n // n_raw] = 0.5 * (wprev + wnew)
            Praw[:, :, n // n_raw] = 0.5 * (P2[:, :, 0] + P2[:, :, 1])                     # P na face onde mora w
        wprev = wnew
        P0, P1, P2 = P1, P2, P0
    return Wraw, Praw


def gera_dados(V, R, n_p, p_frac, n_proc=None):
    """V, R: (linhas, colunas) do modelo; o plano de registro fica entre as linhas Z_REG e Z_REG+1.
    Retorna P_sens (n_p, N_SENS, ns_rec), W_sens (n_col, n_p, N_SENS, ns_rec) float32, p, q_off, nt.
    Amostra i do registro <-> t = i*Ts; a amostra padrao q (pulso em q = 1) e i = q + N0 - 1  (q_off = N0 - 1)."""
    Ts = 2 * DT_REC
    sub_V = np.ascontiguousarray(V[Z_REG + 1:].T); sub_R = np.ascontiguousarray(R[Z_REG + 1:].T)     # (n_col, nz)
    n_col = sub_V.shape[0]
    p = np.linspace(0.0, p_frac / C_MAX, n_p)
    atr = np.outer(p, np.arange(N_SENS) * DX_SENS)                       # atraso (s) do sensor n no canal m
    nrec = int(round(T_TOTAL / DT_REC)) + 1; nrec -= nrec % 2
    ns = nrec // 2; nt = 2 * ns + 4
    extra = int(np.ceil(atr.max() / Ts)) + 2                              # amostras a mais: os sensores atrasados ainda veem o fim da serie
    ns_sim = ns + extra; ns_rec = ns + N0 - 1 + extra
    c_eff = float((sub_V.max() / np.sqrt(1.0 - (p[-1] * sub_V.max()) ** 2)))             # maior velocidade vertical efetiva (canal mais obliquo)
    n_raw = int(np.ceil((Ts / 4) / (CFL * DZ / c_eff))); dt = (Ts / 4) / n_raw
    tab, dt_tab = tabela_pulso(F_MAX, N0 * Ts, dt / 8, (ns_sim + N0 + 2) * Ts)
    T_sim = (ns_sim + N0) * Ts + 0.05
    nsteps = n_raw * int(np.ceil(T_sim / (Ts / 4)))
    nproc = n_proc or cpu_count()
    blocos = np.array_split(np.arange(n_col), max(1, nproc * 2))
    print(f"{n_col} colunas, {n_p} canais (p_max c_max = {p_frac:.2f}), {N_SENS} sensores, atraso max = {atr.max()*1e3:.0f} ms, "
          f"c_vertical_max = {c_eff:.0f} m/s, dt = {dt*1e6:.1f} us ({n_raw} passos por Ts/4), {nsteps} passos, dz = {DZ} m, banda 0-{F_MAX:g} Hz", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(simula, [(sub_V[b], sub_R[b], p, dt, n_raw, nsteps, tab, dt_tab) for b in blocos])
    print(f"FD 1D: {(time.time()-t0)/60:.1f} min", flush=True)
    raw = np.concatenate([r[0] for r in res], axis=0); rawP = np.concatenate([r[1] for r in res], axis=0)     # (n_col, n_p, n_out)
    t_raw = np.arange(raw.shape[2]) * (Ts / 4)
    ti = np.arange(ns_rec) * Ts                                                                 # tempo de cada amostra do registro
    tp = np.arange(len(tab)) * dt_tab
    P_sens = np.zeros((n_p, N_SENS, ns_rec))
    for m in range(n_p):
        P_sens[m] = np.interp(ti[None, :] - atr[m][:, None], tp, tab, left=0.0, right=0.0)      # pulso prescrito, atrasado em cada sensor
    W_sens = np.zeros((n_col, n_p, N_SENS, ns_rec), np.float32)
    for k in range(n_col):
        for m in range(n_p):
            tt = ti[None, :] - atr[m][:, None]                                                  # (N_SENS, ns_rec): tempo no plano da fonte
            cos_t = np.sqrt(1.0 - (p[m] * sub_V[k, 0]) ** 2)
            Zp = 0.5 * (sub_R[k, 0] + sub_R[k, 1]) * sub_V[k, 0] / cos_t; dl = DZ * cos_t / (2.0 * sub_V[k, 0])
            D = 0.5 * (rawP[k, m] + Zp * raw[k, m]); U = 0.5 * (rawP[k, m] - Zp * raw[k, m])
            sD, sU = CubicSpline(t_raw, D), CubicSpline(t_raw, U)
            def av(sp, t):                      # a solucao e nula antes de t = 0 (o pulso so comeca em ~N0*Ts)
                return np.where((t >= 0) & (t <= t_raw[-1]), sp(np.clip(t, 0, t_raw[-1])), 0.0)
            if DATUM:                           # leva W do plano de registro (meia celula abaixo do topo) ao plano da fonte
                W_sens[k, m] = ((av(sD, tt + dl) - av(sU, tt - dl)) / Zp).astype(np.float32)
            else:
                W_sens[k, m] = av(CubicSpline(t_raw, raw[k, m]), tt).astype(np.float32)
    return P_sens, W_sens, p, N0 - 1, nt


def carrega_modelo(arq='marmousi_matrizes.mat', ni=2800, sig=3.0, decim=2, dx_col=50.0):
    """Mesmo pre-processamento do FD 2D: suaviza (sig celulas), 2800 linhas, grade 2.5 m, colunas a cada 50 m."""
    import scipy.io as sio
    from scipy.ndimage import gaussian_filter
    d = sio.loadmat(arq)
    dx = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    V = gaussian_filter(np.asarray(d['Vp'], float), sigma=sig)[:ni][::decim, ::decim]
    R = gaussian_filter(np.asarray(d['Rho'], float), sigma=sig)[:ni][::decim, ::decim]
    k = int(round(dx_col / (dx * decim)))
    return np.ascontiguousarray(V[:, ::k]), np.ascontiguousarray(R[:, ::k]), dx_col


if __name__ == '__main__':
    arq = sys.argv[1] if len(sys.argv) > 1 else 'marmousi_matrizes.mat'
    V, R, DXC = carrega_modelo(arq)
    P_sens, W_sens, p, q_off, nt = gera_dados(V, R, N_P, P_FRAC)
    np.savez('fd1d_sens.npz', P_sens=P_sens, W_sens=W_sens, p=p, Vp_real=V, Rho_real=R, dt_rec=DT_REC, dt=2.8e-4, dx=DZ, dz=DZ,
             z_reg=Z_REG, dx_col=DXC, f_max=F_MAX, N_sens=N_SENS, dx_sens=DX_SENS, Ts=2 * DT_REC, q_off=q_off, nt=nt)
    print('fd1d_sens.npz pronto', W_sens.shape, flush=True)