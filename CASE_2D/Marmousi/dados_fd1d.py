import sys, os, time
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# GERADOR FD 1D por modo (janela ESTRATIFICADA), sem omega_0, mesmo esquema de geracao do tiro pontual com janela de sensores.
#
# Para cada perfil k: o meio sob a janela e a coluna k do Marmousi (estratificacao).  Fonte gaussiana (no tempo, em Z_SRC) no CENTRO de uma janela de
# N_SENS sensores a DX_SENS (+-750 m); a janela anda DX_COL = 50 m.  A transformada de Fourier em x (periodica no comprimento N*DX_SENS, como no
# reticulado de Gladwell) desacopla o problema 2D em um problema 1D no tempo para cada numero de onda xi_k = 2 pi k/(N dx), k = 0..N//2:
#       rho dW/dt = -dP/dz        dq/dt = (xi^2/rho) P        dP/dt = -rho c^2 (dW/dz + q)          (q = i xi U; U = velocidade horizontal)
# (k = 0: acustica 1D, INCIDENCIA NORMAL, p = 0).  Resolvido por diferencas finitas (leapfrog, grade deslocada, mesma discretizacao do FD 2D),
# TOPO ABSORVENTE (sem superficie livre: ela prende as multiplas de superficie e destroi a razao W/P) e PML no fundo; malha refinada REF x.  A amplitude de cada modo e a transformada da fonte (gaussiana em x, desvio SIGX_M).
# Sensores:  S(x_n, t) = (1/N) [ F_0(t) + 2 sum_{k>=1} F_k(t) cos(xi_k x_n) ]   com F_k = campo do modo k no plano de registro (entre as linhas Z_REG e Z_REG+1).
# Saida: dados_fd1d_pontual.npz (mesmas chaves do FD 2D; tempo_alinhado = 1).
# Uso:  python gera_fd1d_k0.py [marmousi_matrizes.mat] [ini:fim:passo (perfis)] [saida.npz]
# ---------------------------------------------------------------------------------------------
DECIM = 2; NI = 2800; SIG = 3.0
Z_REG = 8; Z_SRC = 4                  # indices na malha do Marmousi decimado (dz = 2,5 m): plano de registro a 22,5 m, fonte a 10 m
REF = int(os.environ.get('REF', 2))    # refino do FD: dz_FD = 2,5/REF m (REF=2 -> 1,25 m; REF=1 reproduz a malha antiga)
DT_TAU = 4.5e-3; TS = 2 * DT_TAU; T_TOTAL = 4.0; T_REC = float(os.environ.get('TREC', 10.0))
DX_COL = 50.0; N_SENS = 31; DX_SENS = 50.0
S_SRC = 8e-3; T0 = 0.06; SIGX_M = float(os.environ.get('SIGX', 50.0))
L_PML = 60 * REF; N_SUB = 12 * REF   # celulas de PML no fundo (150 m); passos de tempo por DT_TAU (REF=2: dt = 0,1875 ms, CFL = 0,70 para c_max = 4700 m/s)


ZREG_F = REF * (Z_REG + 1) - 1; ZSRC_F = REF * Z_SRC + REF // 2   # plano entre os nos ZREG_F e ZREG_F+1 (= entre as linhas Z_REG e Z_REG+1 originais)


def perfil_fd(args):
    ks, Vc, Rc, dz = args; Z_REG, Z_SRC = ZREG_F, ZSRC_F                               # Vc, Rc: (B, nz) colunas ja com padding (PML) no fundo
    B, nz = Vc.shape; K = N_SENS // 2; M = K + 1
    xi = 2 * np.pi * np.arange(M) / (N_SENS * DX_SENS); a = np.exp(-0.5 * (xi * SIGX_M) ** 2)         # amplitude do modo (transformada da fonte)
    dt = DT_TAU / N_SUB; nsteps = N_SUB * int(round(T_REC / DT_TAU)); nrec = nsteps // N_SUB + 1
    rho = Rc[:, None, :]; c2 = Vc[:, None, :] ** 2
    rf = 0.5 * (rho[..., :-1] + rho[..., 1:])
    R_c2 = dt * rho * c2 / dz; invrf = dt / (rf * dz)
    sig = np.zeros(nz); sigf = np.zeros(nz - 1); Lp = L_PML; cmax = float(Vc.max())
    smax = -(3.0 + 1.0) * cmax / (2.0 * Lp * dz) * np.log(1e-4)
    for i in range(nz):
        if i >= nz - Lp: sig[i] = smax * ((i - (nz - Lp) + 1) / Lp) ** 3
    for i in range(nz - 1):
        if i + 0.5 >= nz - Lp: sigf[i] = smax * ((i + 0.5 - (nz - Lp) + 1) / Lp) ** 3
    aw = (sigf * dt / 2)[None, None, :]; ap = (sig * dt / 2)[None, None, :]
    xi2 = (xi ** 2)[None, :, None]; amp = a[None, :]
    Z0t = (Rc[:, 0] * Vc[:, 0])[:, None]
    P1 = np.zeros((B, M, nz)); P2 = np.zeros((B, M, nz)); W = np.zeros((B, M, nz - 1)); q = np.zeros((B, M, nz))
    Pr = np.zeros((B, M, nrec)); Wr = np.zeros((B, M, nrec))
    for n in range(1, nsteps + 1):
        P = P1 + P2
        q += dt * xi2 * P / rho
        P1[..., 1:-1] = ((1 - ap[..., 1:-1]) * P1[..., 1:-1] - R_c2[..., 1:-1] * (W[..., 1:] - W[..., :-1])) / (1 + ap[..., 1:-1])
        P2[..., 1:-1] -= R_c2[..., 1:-1] * dz * q[..., 1:-1]
        t = n * dt; u = (t - T0) / S_SRC
        P1[:, :, Z_SRC] += amp * np.exp(-u * u)
        P2[..., 0] = 0.0
        P1[..., 0] -= R_c2[..., 0] * (W[..., 0] + P1[..., 0] / Z0t)       # topo absorvente: onda ascendente sai sem reflexao (P = -Z W)
        P = P1 + P2
        Wn = ((1 - aw) * W - invrf * (P[..., 1:] - P[..., :-1])) / (1 + aw)
        if n % N_SUB == 0:
            j = n // N_SUB
            Pr[:, :, j] = 0.5 * (P[..., Z_REG] + P[..., Z_REG + 1]); Wr[:, :, j] = 0.5 * (W[..., Z_REG] + Wn[..., Z_REG])
        W = Wn
    return ks, Pr, Wr


def reamostra(X, ns_out):
    nraw = X.shape[-1]; F = np.fft.rfft(X, axis=-1); fr = np.fft.rfftfreq(nraw, DT_TAU)
    F[..., fr > 1.0 / (2 * TS)] = 0.0
    return np.fft.irfft(F, nraw, axis=-1)[..., ::2][..., :ns_out]


if __name__ == '__main__':
    arq = sys.argv[1] if len(sys.argv) > 1 else 'marmousi_matrizes.mat'
    sel = sys.argv[2] if len(sys.argv) > 2 else ':'
    saida = sys.argv[3] if len(sys.argv) > 3 else 'dados_fd1d_pontual.npz'
    d = sio.loadmat(arq); dx0 = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    Vm = np.ascontiguousarray(gaussian_filter(np.asarray(d['Vp'], float), SIG)[:NI][::DECIM, ::DECIM])
    Rm = np.ascontiguousarray(gaussian_filter(np.asarray(d['Rho'], float), SIG)[:NI][::DECIM, ::DECIM])
    dz = dx0 * DECIM; idx_col = int(round(DX_COL / dz)); cols = np.arange(0, Vm.shape[1], idx_col)
    a_ = [int(v) if v else None for v in (sel.split(':') + ['', '', ''])[:3]]; ks = list(range(len(cols)))[slice(*a_)]
    Vp = np.pad(np.repeat(Vm[:, cols[ks]], REF, axis=0), ((0, L_PML), (0, 0)), mode='edge').T; Rp = np.pad(np.repeat(Rm[:, cols[ks]], REF, axis=0), ((0, L_PML), (0, 0)), mode='edge').T
    tar = [(np.array([i]), Vp[i:i + 1], Rp[i:i + 1], dz / REF) for i in range(len(ks))]           # uma tarefa por coluna (cada uma roda em um nucleo)
    print(f'{len(ks)} perfis, 1 por nucleo | {N_SENS//2+1} modos | passo {DT_TAU/N_SUB*1e3:g} ms | dz_FD {dz/REF:g} m | T_REC {T_REC:g} s | sigma_x {SIGX_M:g} m', flush=True)
    t0_ = time.time(); res = []
    print(f'Usando {cpu_count()} nucleos', flush=True)
    with Pool(cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(perfil_fd, tar)):
            res.append(r); print(f'perfil {i+1}/{len(tar)} concluido (coluna {int(r[0][0])}, x = {cols[ks[int(r[0][0])]] * dz:.0f} m) | {(time.time()-t0_)/60:.1f} min', flush=True)
    res.sort(key=lambda r: r[0][0])
    Pm = np.concatenate([r[1] for r in res]); Wm = np.concatenate([r[2] for r in res])          # (n, M, nrec)
    ns_rec = int(T_REC / TS); Pm = reamostra(Pm, ns_rec); Wm = reamostra(Wm, ns_rec)
    xi = 2 * np.pi * np.arange(N_SENS // 2 + 1) / (N_SENS * DX_SENS); xs = (np.arange(N_SENS) - N_SENS // 2) * DX_SENS
    cosm = np.cos(xi[None, :] * xs[:, None]) * np.where(np.arange(len(xi)) == 0, 1.0, 2.0)[None, :] / N_SENS
    P_sens = np.einsum('nk,pkt->npt', cosm, Pm.transpose(1, 0, 2)).astype(np.float32) if False else np.einsum('sk,nkt->nst', cosm, Pm).astype(np.float32)
    W_sens = np.einsum('sk,nkt->nst', cosm, Wm).astype(np.float32)
    Nf = 1 << int(np.ceil(np.log2(4 * ns_rec))); ns = int(round(T_TOTAL / TS))
    np.savez(saida, P_sens=P_sens, W_sens=W_sens, Vp_real=Vm[:, cols[ks]], Rho_real=Rm[:, cols[ks]], dx=dz, dz=dz, z_reg=Z_REG, dx_col=DX_COL,
             dt_rec=DT_TAU, Ts=TS, nt=2 * ns + 4, N_sens=N_SENS, dx_sens=DX_SENS, Nf=Nf, tempo_alinhado=1, x0=cols[ks[0]] * dz, s_src=S_SRC, t0=T0, sigx=SIGX_M)
    print('Dados salvos:', W_sens.shape, f'| {(time.time()-t0_)/60:.1f} min')