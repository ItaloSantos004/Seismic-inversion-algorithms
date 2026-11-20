import sys, time
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# FD 2D + PML com ONDAS PLANAS p-fixas e SENSORES (sem F0, sem slant-stack na fonte).
# Equacao da onda 2D com densidade variavel  U_tt = Vp^2 rho div( (1/rho) grad U )  (U = pressao), 2a ordem, PML em forma de fluxo.
# FONTE: pressao prescrita no topo, uma ONDA PLANA por canal p:   U(x, topo, t) = pulso(t - p x)   (arranjo de fontes com atraso linear).
#        Pulso de banda 0..F_MAX, centrado em N0*Ts (o corte causal fica longe, na cauda da sinc).  Cada canal e uma simulacao (em paralelo).
# SENSORES: W (velocidade vertical) gravada em TODAS as colunas a cada DX_COL (= DX_SENS).  O perfil k usa a janela de N_SENS colunas vizinhas
#        (k .. k+N_SENS-1, 1,55 km) e o sensor n da janela grava  S_n(t) = raw_{k+n}(t + p x_k)  =  C(t - p n DX_SENS)  num meio homogeneo.
#        Aqui a coluna NAO e a mesma em todos os sensores: o meio varia lateralmente, o espalhamento 2D e a media lateral da janela
#        (o atraso-e-soma da inversao) sao FISICOS.  P e gravado como o W (media das 2 linhas da face) e levado ao plano da fonte com a correcao de datum.
# Saida (fd2d_sens.npz): P_sens e W_sens (n_perfis, n_p, N_SENS, ns_rec) float32 (P e W MEDIDOS nos sensores); perfis = colunas centrais das janelas
#        (x0 = posicao do primeiro perfil).  Mesmo formato dos geradores 1D: a inversao e a mesma (inversao_sens.py).
# Uso:  python gera_fd2d_sens.py [marmousi_matrizes.mat]
# ---------------------------------------------------------------------------------------------
N0 = 16                      # o pulso e centrado em N0*Ts; os dados voltam N0-1 amostras depois (q_off)


def perfis(Nz, Nx, L_pml, dx, V_max, R, n_pml):
    """amortecimento do PML (laterais e fundo; o topo e o plano de fonte e nao tem PML)"""
    d_max = -((n_pml + 1.0) * V_max) / (2.0 * L_pml * dx) * np.log(R)

    def damp(pos, L):
        if pos < 0: return 0.0
        if pos > L: return d_max
        return d_max * (pos / L) ** n_pml

    sx = np.zeros(Nx); sx_half = np.zeros(Nx); sz = np.zeros(Nz); sz_half = np.zeros(Nz)
    for j in range(Nx):
        if j < L_pml:
            sx[j] = damp(L_pml - j, L_pml); sx_half[j] = damp(L_pml - (j + 0.5), L_pml)
        elif j >= Nx - L_pml:
            d = j - (Nx - L_pml)
            sx[j] = damp(d + 1, L_pml); sx_half[j] = damp(d + 0.5, L_pml)
    for i in range(Nz):
        if i >= Nz - L_pml:
            d = i - (Nz - L_pml)
            sz[i] = damp(d + 1, L_pml); sz_half[i] = damp(d + 0.5, L_pml)
    return sx, sx_half, sz, sz_half


def tabela_pulso(f_max, td, dt_tab, t_max, nb=2, df=0.02):
    """pulso de banda [0, f_max] com borda superior suave (nb bins), centrado em td, cortado em t < 0 (causal)"""
    f = np.arange(0.0, f_max + df / 2, df); B = np.ones_like(f)
    for q in range(nb):
        B[-1 - q] = np.sin(np.pi * (q + 1) / (2 * (nb + 1))) ** 2
    t = np.arange(0.0, t_max, dt_tab)
    tab = np.zeros(len(t))
    for a in range(0, len(t), 2000):
        tab[a:a + 2000] = (B[None, :] * np.cos(2 * np.pi * f[None, :] * (t[a:a + 2000, None] - td))).sum(1) * df
    return tab, dt_tab


def simula(args):
    """uma onda plana (slowness pm): retorna W gravado a cada Ts/4 nas colunas de saida, shape (n_col, n_raw)"""
    (Vp, Rho, dx, dt, n_raw, nsteps, sx, sx_half, sz, sz_half, jl, jr, ib, pm, x_dom, cols, tab, dt_tab) = args
    Nz, Nx = Vp.shape
    Vp_sq = Vp ** 2
    Fx = 2.0 / (Rho[:, 1:] + Rho[:, :-1]); Fz = 2.0 / (Rho[1:, :] + Rho[:-1, :])       # 1/rho nas faces
    A = Vp_sq * Rho * (dt * dt) / (dx * dx)
    U0 = np.zeros((Nz, Nx)); U1 = np.zeros((Nz, Nx)); U2 = np.zeros((Nz, Nx))
    Qx = np.zeros((Nz, Nx)); Qz = np.zeros((Nz, Nx))
    fx = np.zeros((Nz, Nx - 1)); fz = np.zeros((Nz - 1, Nx))
    rho_face = 0.5 * (Rho[0, cols] + Rho[1, cols])
    wprev = np.zeros(len(cols)); n_out = nsteps // n_raw + 1
    Wraw = np.zeros((len(cols), n_out)); Praw = np.zeros((len(cols), n_out))
    atraso = pm * x_dom                                                  # atraso (s) do pulso em cada coluna
    # PML com variaveis auxiliares em forma de FLUXO (Q ~ (1/rho) grad U) e operador multiplicado por rho: exato para ondas
    # verticais nas faixas laterais mesmo com rho variavel (a forma sem o fator rho deixa amortecimento residual nas interfaces)
    # retangulos de PML (laterais e fundo), com 3 celulas de folga; fora deles o PML e nulo (mesmo resultado)
    rects = [(0, Nz, 0, jl + 3), (0, Nz, jr - 3, Nx), (ib - 3, Nz, jl + 3, jr - 3)]

    Qxo = np.zeros((Nz, Nx)); Qzo = np.zeros((Nz, Nx))                  # valores anteriores (Q vive em n+1/2: a media da o tempo n)

    def pml_q(i0, i1, j0, j1):
        ia, ib_ = max(i0, 1), min(i1, Nz - 1); ja, jb = j0, min(j1, Nx - 1)           # Qx: i = 1..Nz-2, j = j0..Nx-2
        sxh = sx_half[ja:jb][None, :]; szr = sz[ia:ib_][:, None]
        dux = Fx[ia:ib_, ja:jb] * (U1[ia:ib_, ja + 1:jb + 1] - U1[ia:ib_, ja:jb]) / dx      # gradiente / rho (fluxo)
        Qxo[ia:ib_, ja:jb] = Qx[ia:ib_, ja:jb]
        Qx[ia:ib_, ja:jb] = ((1 - sxh * dt / 2) * Qx[ia:ib_, ja:jb] - dt * (sxh - szr) * dux) / (1 + sxh * dt / 2)
        ia2, ib2 = i0, min(i1, Nz - 1); ja2, jb2 = max(j0, 1), j1                       # Qz: i = i0..Nz-2, j = 1..
        szh = sz_half[ia2:ib2][:, None]; sxc = sx[ja2:jb2][None, :]
        duz = Fz[ia2:ib2, ja2:jb2] * (U1[ia2 + 1:ib2 + 1, ja2:jb2] - U1[ia2:ib2, ja2:jb2]) / dx
        Qzo[ia2:ib2, ja2:jb2] = Qz[ia2:ib2, ja2:jb2]
        Qz[ia2:ib2, ja2:jb2] = ((1 - szh * dt / 2) * Qz[ia2:ib2, ja2:jb2] - dt * (szh - sxc) * duz) / (1 + szh * dt / 2)

    def pml_u(i0, i1, j0, j1):
        iu0, iu1 = max(i0, 1), min(i1, Nz - 1); ju0, ju1 = max(j0, 1), min(j1, Nx - 1)  # U (pontos interiores do retangulo)
        sl = (slice(iu0, iu1), slice(ju0, ju1))
        lap = (fx[iu0:iu1, ju0:ju1] - fx[iu0:iu1, ju0 - 1:ju1 - 1] + fz[iu0:iu1, ju0:ju1] - fz[iu0 - 1:iu1 - 1, ju0:ju1])
        qx = 0.5 * (Qx[iu0:iu1, ju0 - 1:ju1] + Qxo[iu0:iu1, ju0 - 1:ju1])               # Q no tempo n (media de n-1/2 e n+1/2)
        qz = 0.5 * (Qz[iu0 - 1:iu1, ju0:ju1] + Qzo[iu0 - 1:iu1, ju0:ju1])
        op = Rho[sl] * (lap / (dx * dx) + (qx[:, 1:] - qx[:, :-1]) / dx + (qz[1:, :] - qz[:-1, :]) / dx)
        al = sx[ju0:ju1][None, :] + sz[iu0:iu1][:, None]; be = sx[ju0:ju1][None, :] * sz[iu0:iu1][:, None]
        U2[sl] = (2 * U1[sl] - (1 - al * dt / 2) * U0[sl] + dt * dt * (Vp_sq[sl] * op - be * U1[sl])) / (1 + al * dt / 2)

    t_ini = time.time(); passo_print = max(1, nsteps // 100)
    for n in range(1, nsteps + 1):
        if n % passo_print == 0:
            dec = time.time() - t_ini
            print(f"onda plana p = {pm:.2e}: passo {n}/{nsteps} ({100*n/nsteps:.0f}%) | {dec/60:.1f} min | faltam ~{dec*(nsteps-n)/n/60:.1f} min", flush=True)
        np.subtract(U1[:, 1:], U1[:, :-1], out=fx); fx *= Fx
        np.subtract(U1[1:, :], U1[:-1, :], out=fz); fz *= Fz
        lap = fx[1:-1, 1:] - fx[1:-1, :-1] + fz[1:, 1:-1] - fz[:-1, 1:-1]
        U2[1:-1, 1:-1] = 2 * U1[1:-1, 1:-1] - U0[1:-1, 1:-1] + A[1:-1, 1:-1] * lap
        for r in rects:
            pml_q(*r)
        for r in rects:
            pml_u(*r)
        U2[:, 0] = U2[:, 1]; U2[:, -1] = U2[:, -2]                       # paredes laterais de Neumann (exatas para a onda plana vertical)
        U2[0, :] = np.interp(n * dt - atraso, np.arange(len(tab)) * dt_tab, tab, left=0.0, right=0.0)   # fonte: pressao prescrita
        wnew = wprev - dt * (U2[1, cols] - U2[0, cols]) / (dx * rho_face)
        if n % n_raw == 0:
            Wraw[:, n // n_raw] = 0.5 * (wprev + wnew)
            Praw[:, n // n_raw] = 0.5 * (U2[0, cols] + U2[1, cols])                  # P na face onde mora w (MEDIDO, como o W)
        wprev = wnew
        U0, U1, U2 = U1, U2, U0
    return Wraw, Praw


def gera_dados(Vm, Rm, dx, dx_col, dt_rec, f_max, T_total, n_p, p_frac, c_max, L_pml, n_sens=31, CFL=0.75, R=1e-4, n_pml=3.0, z_reg=8, n_proc=None):
    """Vm, Rm: modelo (linhas, colunas) na grade usada. Plano de fonte/registro entre as linhas z_reg e z_reg+1. dx_sens = dx_col."""
    assert f_max < 1.0 / (4 * dt_rec), 'F_MAX deve ser menor que 1/(4 dt_rec)'
    Ts = 2 * dt_rec
    sub_V = np.ascontiguousarray(Vm[z_reg + 1:]); sub_R = np.ascontiguousarray(Rm[z_reg + 1:])
    idx_col = int(round(dx_col / dx)); assert abs(idx_col * dx - dx_col) < 1e-9
    Nz = sub_V.shape[0] + L_pml; Nx = sub_V.shape[1] + 2 * L_pml
    Vp = np.pad(sub_V, ((0, L_pml), (L_pml, L_pml)), mode='edge'); Rho = np.pad(sub_R, ((0, L_pml), (L_pml, L_pml)), mode='edge')
    sx, sx_half, sz, sz_half = perfis(Nz, Nx, L_pml, dx, float(Vp.max()), R, n_pml)
    jl, jr, ib = L_pml, Nx - L_pml, Nz - L_pml
    dt_cfl = dx / (float(Vp.max()) * np.sqrt(2.0))
    n_raw = int(np.ceil((Ts / 4) / (CFL * dt_cfl))); dt = (Ts / 4) / n_raw           # gravamos a cada Ts/4
    cols = L_pml + np.arange(0, sub_V.shape[1], idx_col)
    x_dom = np.arange(Nx) * dx
    n_col = len(cols); n_prof = n_col - n_sens + 1
    assert n_prof >= 4, 'poucas colunas para as janelas de sensores'
    nrec = int(round(T_total / dt_rec)) + 1; nrec -= nrec % 2
    ns = nrec // 2; nt = 2 * ns + 4
    p = np.linspace(0.0, p_frac / c_max, n_p)
    atr_sens = np.outer(p, np.arange(n_sens) * dx_col)                               # atraso (s) do sensor n no canal m
    extra = int(np.ceil(atr_sens.max() / Ts)) + 2
    ns_rec = ns + N0 - 1 + extra
    tab, dt_tab = tabela_pulso(f_max, N0 * Ts, dt / 8, 2 * N0 * Ts)
    x_ult = x_dom[cols[n_prof - 1]]                                                  # primeiro sensor da ultima janela
    tarefas = []
    for pm in p:
        T_sim = (ns_rec + 2) * Ts + 0.05 + pm * x_ult
        nsteps = n_raw * int(np.ceil(T_sim / (Ts / 4)))
        tarefas.append((Vp, Rho, dx, dt, n_raw, nsteps, sx, sx_half, sz, sz_half, jl, jr, ib, pm, x_dom, cols, tab, dt_tab))
    print(f"Dominio {Nz} x {Nx} | {n_col} colunas -> {n_prof} perfis de {n_sens} sensores | {n_p} ondas planas, p_max c_max = {p_frac:.2f} | dt = {dt*1e6:.1f} us "
          f"({n_raw} passos por Ts/4) | passos: {[t[5] for t in tarefas]} | Delta tau = {dt_rec*1e3:.1f} ms, banda 0-{f_max:g} Hz", flush=True)
    with Pool(n_proc or min(cpu_count(), n_p)) as pool:
        res = pool.map(simula, tarefas)
    raws = [r[0] for r in res]; rawsP = [r[1] for r in res]
    topo = (sub_V[0, ::idx_col], 0.5 * (sub_R[0, ::idx_col] + sub_R[1, ::idx_col]), dx)       # velocidade/densidade da camada de topo em cada coluna
    P_sens, W_sens = monta_sensores(raws, rawsP, p, tab, dt_tab, x_dom[cols], dx_col, dt_rec, ns_rec, n_sens, topo)
    return P_sens, W_sens, p, N0 - 1, nt, idx_col, dt, n_sens // 2, (raws, rawsP, topo)


def monta_sensores(raws, rawsP, p, tab, dt_tab, x_cols, dx_sens, dt_rec, ns_rec, n_sens, topo, datum=True):
    """raws[m], rawsP[m] (n_col, n_out): W e P MEDIDOS em cada coluna (face entre as 2 primeiras linhas, gravados a cada Ts/4).
    Janela k = colunas k..k+n_sens-1:  sensor n, amostra i  <-  coluna k+n no tempo global i Ts + p x_k.
    datum = True: leva P e W da face (meia celula abaixo do plano da fonte) ao plano da fonte, separando a onda descendente e a ascendente na
    camada de topo (homogenea):  D = (P + Zp W)/2,  U = (P - Zp W)/2,  P_src = D(t+dl) + U(t-dl),  W_src = (D(t+dl) - U(t-dl))/Zp.
    datum = False: usa P e W como gravados.  Separado da simulacao para testar outras janelas/canais SEM resimular."""
    Ts = 2 * dt_rec; n_p = len(p); n_col = raws[0].shape[0]; n_prof = n_col - n_sens + 1
    Vtop, Rtop, dz = topo
    ti = np.arange(ns_rec) * Ts
    P_sens = np.zeros((n_prof, n_p, n_sens, ns_rec), np.float32); W_sens = np.zeros((n_prof, n_p, n_sens, ns_rec), np.float32)
    for m, pm in enumerate(p):
        t_raw = np.arange(raws[m].shape[1]) * (Ts / 4)
        cosv = np.sqrt(1.0 - (pm * Vtop) ** 2); Zp = Rtop * Vtop / cosv; dl = dz * cosv / (2.0 * Vtop)
        sD = [CubicSpline(t_raw, 0.5 * (rawsP[m][j] + Zp[j] * raws[m][j])) for j in range(n_col)]
        sU = [CubicSpline(t_raw, 0.5 * (rawsP[m][j] - Zp[j] * raws[m][j])) for j in range(n_col)]
        for k in range(n_prof):
            tt = ti + pm * x_cols[k]
            for n in range(n_sens):
                j = k + n
                d_ = sD[j](np.clip(tt + (dl[j] if datum else 0.0), 0, t_raw[-1])); u_ = sU[j](np.clip(tt - (dl[j] if datum else 0.0), 0, t_raw[-1]))
                P_sens[k, m, n] = d_ + u_; W_sens[k, m, n] = (d_ - u_) / Zp[j]
    return P_sens, W_sens


if __name__ == '__main__':
    arq = sys.argv[1] if len(sys.argv) > 1 else 'marmousi_matrizes.mat'
    ni = 2800            # linhas do modelo (na grade original de 1.25 m)
    DECIM = 2            # 2: grade de 2.5 m
    dx_col = 50.0        # distancia entre colunas = espacamento dos sensores (m)
    N_SENS = 31          # sensores por perfil (janela de 1,55 km)
    L_pml_m = 750.0      # espessura do PML (m)
    dt_rec = 4.5e-3      # Delta tau: tempo de ida de cada camada da inversao (s)
    f_max = 55.0         # banda 0..f_max (Hz); precisa ser < 1/(4 dt_rec) = 55.6 Hz
    T_total = 4.0        # janela de dados por perfil (s)
    n_p, p_frac, c_max = 6, 0.9, 5100.0     # n_p ondas planas, p = 0 .. p_frac/c_max (uma simulacao por canal; use no maximo n_p processos)
    z_reg = 8            # plano de registro entre as linhas z_reg e z_reg+1 (na grade usada)
    sig = 3.0            # suavizacao do modelo (celulas de 1.25 m)

    dados = sio.loadmat(arq)
    dx = float(np.squeeze(dados['dx'])) if 'dx' in dados else 1.25
    Vm = gaussian_filter(np.ascontiguousarray(dados['Vp']).astype(np.float64), sigma=sig)[:ni]
    Rm = gaussian_filter(np.ascontiguousarray(dados['Rho']).astype(np.float64), sigma=sig)[:ni]
    Vm = np.ascontiguousarray(Vm[::DECIM, ::DECIM]); Rm = np.ascontiguousarray(Rm[::DECIM, ::DECIM])
    dx *= DECIM
    L_pml = int(round(L_pml_m / dx))
    P_sens, W_sens, p, q_off, nt, idx_col, dt, meio, _ = gera_dados(Vm, Rm, dx, dx_col, dt_rec, f_max, T_total, n_p, p_frac, c_max, L_pml, n_sens=N_SENS, z_reg=z_reg)
    n_prof = W_sens.shape[0]
    np.savez('fd2d_sens.npz', P_sens=P_sens, W_sens=W_sens, p=p, Vp_real=Vm[:, ::idx_col][:, meio:meio + n_prof], Rho_real=Rm[:, ::idx_col][:, meio:meio + n_prof],
             dt_rec=dt_rec, dt=dt, dx=dx, dz=dx, z_reg=z_reg, dx_col=dx_col, f_max=f_max, N_sens=N_SENS, dx_sens=dx_col, Ts=2 * dt_rec, q_off=q_off, nt=nt,
             x0=meio * dx_col)
    print("Dados salvos: fd2d_sens.npz", W_sens.shape)