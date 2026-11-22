import sys, os, time, ctypes, subprocess
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# GERADOR FD 2D + PML, tiro pontual com janela de sensores que anda pelo Marmousi (e dos snapshots para o video).
#
# Para cada perfil k (uma coluna a cada 50 m): recorta do Marmousi suavizado REAL a faixa em torno da coluna (janela de N_SENS = 31 sensores,
# espacados de 50 m, +-750 m, mais margem e PML), coloca uma fonte gaussiana (pulso gaussiano de pressao no tempo, gaussiana de 50 m em x)
# no CENTRO da janela, perto do topo, e propaga a onda acustica 2D (densidade variavel) com PML nos quatro lados (inclusive o topo,
# acima do plano de registro, sem superficie livre). Os 31 sensores gravam P e W no plano entre as linhas Z_REG e Z_REG+1.
# Cada perfil e um tiro independente (um por nucleo); o campo de pressao de cada janela tambem e guardado (poucos instantes, decimado)
# para o video (video_fd2d.py).
#
# Saidas: dados_fd2d.npz (P_sens, W_sens: n_perfis x 31 x ns, mais o meio real) e dados_fd2d_snaps.npz (campo para o video)
# Uso:    python gera_fd2d.py [marmousi_matrizes.mat] [ini:fim:passo] [saida.npz]      (exemplo de subconjunto: 40:60:1)
# Arquivo unico: o laco em C esta embutido aqui (CODIGO_C) e e compilado sozinho (precisa de gcc).
# ---------------------------------------------------------------------------------------------
DECIM = 2; NI = 2800; SIG = 3.0                 # malha do FD: dx = 1,25 * DECIM = 2,5 m; 2800 linhas (3,5 km)
Z_REG = 8; Z_SRC = 4                            # plano de registro entre as linhas Z_REG e Z_REG+1; fonte na linha Z_SRC
DT_TAU = 4.5e-3; TS = 2 * DT_TAU; T_TOTAL = 4.0
DX_COL = 50.0; N_SENS = 31; DX_SENS = 50.0      # perfis a cada 50 m; 31 sensores a cada 50 m
S_SRC = 8e-3; T0 = 0.06; SIGX_M = 50.0          # pulso gaussiano exp(-((t-T0)/S_SRC)^2); gaussiana em x com desvio de 50 m
L_PML_M = 150.0; MARG_M = 75.0                  # largura da PML e margem alem do ultimo sensor (m)
CFL = 0.75
T_REC = 4.5                                     # tempo gravado (s): a inversao usa 4 s; 4,5 s deixa folga para o filtro da reamostragem (Marmousi: ida e volta ate 3,5 km = 2,7 a 3,2 s)
SNAP_DEC = 8; SNAP_DT = 0.1                # snapshots do video: a cada 8 celulas (20 m), de 0,1 em 0,1 s ao longo de todo o registro (99 quadros)
AQUI = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(AQUI, 'libtiro.so'); FONTE = os.path.join(AQUI, 'libtiro.c')

# Laco de tempo de UM tiro, em C (muito mais rapido que Python). Compilado automaticamente com gcc na primeira execucao.
CODIGO_C = r'''#include <math.h>
#include <stdlib.h>
#include <string.h>
#define IX(i,j) ((size_t)(i)*Nx+(j))
/* Um tiro 2D: fonte gaussiana em z_src (espalhada em x por srcw), registro de P e W em 'ns' sensores no plano z_reg|z_reg+1.
   PML em forma de fluxo (esquerda, direita, fundo e topo). snap: copia decimada do campo P nos passos snap_steps[0..nsnap-1] (crescentes; para o video). */
void tiro(const double*Vp_sq,const double*Rho,const double*A,const double*Fx,const double*Fz,int Nz,int Nx,
 const double*sx,const double*sxh,const double*sz,const double*szh,int jl,int jr,int ib,int it,double dx,double dt,
 int nsteps,int n_rec,double t0,double s,int z_src,int z_reg,const int*sens,int ns,double*Pout,double*Wout,int nrec,
 const double*srcw,float*snap,int nsnap,const int*snap_steps,int s_i0,int s_i1,int s_j0,int s_j1,int s_dec){
  size_t N=(size_t)Nz*Nx;
  double*U0=calloc(N,8),*U1=calloc(N,8),*U2=calloc(N,8),*Qx=calloc(N,8),*Qz=calloc(N,8),*Qxo=calloc(N,8),*Qzo=calloc(N,8);
  double*wprev=calloc(ns,8),*rf=calloc(ns,8); int fs=0;
  int nzs=(s_i1-s_i0+s_dec-1)/s_dec, nxs=(s_j1-s_j0+s_dec-1)/s_dec;
  for(int k=0;k<ns;k++) rf[k]=0.5*(Rho[IX(z_reg,sens[k])]+Rho[IX(z_reg+1,sens[k])]);
  int R[4][4]={{0,Nz,0,jl+3},{0,Nz,jr-3,Nx},{ib-3,Nz,jl+3,jr-3},{0,it+3,jl+3,jr-3}};
  for(int n=1;n<=nsteps;n++){
    for(int r=0;r<4;r++){
      int i0=R[r][0],i1=R[r][1],j0=R[r][2],j1=R[r][3];
      int ia=i0<1?1:i0, ib_=i1<Nz-1?i1:Nz-1, jb=j1<Nx-1?j1:Nx-1;
      for(int i=ia;i<ib_;i++) for(int j=j0;j<jb;j++){
        double d=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])/dx, a=sxh[j]*dt/2;
        Qxo[IX(i,j)]=Qx[IX(i,j)]; Qx[IX(i,j)]=((1-a)*Qx[IX(i,j)]-dt*(sxh[j]-sz[i])*d)/(1+a);}
      int ib2=i1<Nz-1?i1:Nz-1, ja2=j0<1?1:j0;
      for(int i=i0;i<ib2;i++) for(int j=ja2;j<j1;j++){
        double d=Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])/dx, a=szh[i]*dt/2;
        Qzo[IX(i,j)]=Qz[IX(i,j)]; Qz[IX(i,j)]=((1-a)*Qz[IX(i,j)]-dt*(szh[i]-sx[j])*d)/(1+a);}
    }
    for(int i=1;i<Nz-1;i++) for(int j=1;j<Nx-1;j++){
      double lap=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])-Fx[IX(i,j-1)]*(U1[IX(i,j)]-U1[IX(i,j-1)])
                +Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])-Fz[IX(i-1,j)]*(U1[IX(i,j)]-U1[IX(i-1,j)]);
      U2[IX(i,j)]=2*U1[IX(i,j)]-U0[IX(i,j)]+A[IX(i,j)]*lap;}
    for(int r=0;r<4;r++){
      int i0=R[r][0],i1=R[r][1],j0=R[r][2],j1=R[r][3];
      int iu0=i0<1?1:i0, iu1=i1<Nz-1?i1:Nz-1, ju0=j0<1?1:j0, ju1=j1<Nx-1?j1:Nx-1;
      for(int i=iu0;i<iu1;i++) for(int j=ju0;j<ju1;j++){
        double lap=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])-Fx[IX(i,j-1)]*(U1[IX(i,j)]-U1[IX(i,j-1)])
                  +Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])-Fz[IX(i-1,j)]*(U1[IX(i,j)]-U1[IX(i-1,j)]);
        double dqx=0.5*(Qx[IX(i,j)]+Qxo[IX(i,j)]-Qx[IX(i,j-1)]-Qxo[IX(i,j-1)])/dx;
        double dqz=0.5*(Qz[IX(i,j)]+Qzo[IX(i,j)]-Qz[IX(i-1,j)]-Qzo[IX(i-1,j)])/dx;
        double op=Rho[IX(i,j)]*(lap/(dx*dx)+dqx+dqz);
        double al=sx[j]+sz[i], be=sx[j]*sz[i];
        U2[IX(i,j)]=(2*U1[IX(i,j)]-(1-al*dt/2)*U0[IX(i,j)]+dt*dt*(Vp_sq[IX(i,j)]*op-be*U1[IX(i,j)]))/(1+al*dt/2);}
    }
    for(int j=0;j<Nx;j++) U2[IX(0,j)]=0;
    /* fonte: pulso gaussiano em P (plano), forcamento = dt^2 g'(t) espalhado em x por srcw */
    double u=(n*dt-t0)/s, sv=dt*dt*(-2*u/s)*exp(-u*u)/s;
    for(int j=1;j<Nx-1;j++) if(srcw[j]!=0.0) U2[IX(z_src,j)]+=sv*srcw[j];
    for(int k=0;k<ns;k++){int j=sens[k];
      double wn=wprev[k]-dt*(U2[IX(z_reg+1,j)]-U2[IX(z_reg,j)])/(dx*rf[k]);
      if(n%n_rec==0){int idx=n/n_rec; if(idx<nrec){Pout[(size_t)k*nrec+idx]=0.5*(U2[IX(z_reg,j)]+U2[IX(z_reg+1,j)]); Wout[(size_t)k*nrec+idx]=0.5*(wprev[k]+wn);}}
      wprev[k]=wn;}
    if(snap && fs<nsnap && n==snap_steps[fs]){
      for(int ii=0;ii<nzs;ii++) for(int jj=0;jj<nxs;jj++) snap[(size_t)fs*nzs*nxs+(size_t)ii*nxs+jj]=(float)U2[IX(s_i0+ii*s_dec,s_j0+jj*s_dec)];
      fs++;}
    double*tmp=U0;U0=U1;U1=U2;U2=tmp;
  }
  free(U0);free(U1);free(U2);free(Qx);free(Qz);free(Qxo);free(Qzo);free(wprev);free(rf);
}
'''


def compila():
    if not os.path.exists(LIB) or not os.path.exists(FONTE) or open(FONTE).read() != CODIGO_C:
        open(FONTE, 'w').write(CODIGO_C)
        subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', LIB, FONTE, '-lm'])


def perfis(Nz, Nx, L, dx, Vmax, R=1e-4, n=3.0):
    dmax = -((n + 1.0) * Vmax) / (2.0 * L * dx) * np.log(R)
    d = lambda pos, LL: 0.0 if pos < 0 else (dmax if pos > LL else dmax * (pos / LL) ** n)
    sx = np.zeros(Nx); sxh = np.zeros(Nx); sz = np.zeros(Nz); szh = np.zeros(Nz)
    for j in range(Nx):
        if j < L: sx[j] = d(L - j, L); sxh[j] = d(L - (j + 0.5), L)
        elif j >= Nx - L: k = j - (Nx - L); sx[j] = d(k + 1, L); sxh[j] = d(k + 0.5, L)
    for i in range(Nz):
        if i < L: sz[i] = d(L - i, L); szh[i] = d(L - (i + 0.5), L)
        if i >= Nz - L: k = i - (Nz - L); sz[i] = d(k + 1, L); szh[i] = d(k + 0.5, L)
    return sx, sxh, sz, szh


def coeficientes(Vp, Rho, dx, dt):
    """Vp^2, rho, A = Vp^2 rho dt^2/dx^2, Fx = 2/(rho_j + rho_{j+1}), Fz = 2/(rho_i + rho_{i+1})"""
    Fx = np.empty_like(Rho); Fx[:, :-1] = 2.0 / (Rho[:, 1:] + Rho[:, :-1]); Fx[:, -1] = Fx[:, -2]
    Fz = np.empty_like(Rho); Fz[:-1, :] = 2.0 / (Rho[1:, :] + Rho[:-1, :]); Fz[-1, :] = Fz[-2, :]
    return Vp ** 2, Rho, Vp ** 2 * Rho * dt * dt / (dx * dx), Fx, Fz


def une(a): return np.ascontiguousarray(a, dtype=np.float64)


def reamostra(X, ns_out):
    """X (..., nraw) gravado a cada DT_TAU -> a cada TS: passa-baixa ideal em 1/(2 TS) e decimacao por 2"""
    nraw = X.shape[-1]; npad = 2 * nraw                      # zeros no final: o filtro nao 'enrola' o pulso inicial sobre o fim do registro
    F = np.fft.rfft(X, npad, axis=-1); fr = np.fft.rfftfreq(npad, DT_TAU)
    F[..., fr > 1.0 / (2 * TS)] = 0.0
    return np.fft.irfft(F, npad, axis=-1)[..., :nraw][..., ::2][..., :ns_out]


def um_perfil(args):
    (k, Vs, Rs, hw, L_pml, dx, dt, nsteps, n_rec, nrec, sens, sx, sxh, sz, szh, srcw, snap_steps) = args; nsnap = len(snap_steps)
    t_ini = time.time(); lib = ctypes.CDLL(LIB); Nz, Nx = Vs.shape
    Vp_sq, Rho, A, Fx, Fz = coeficientes(une(Vs), une(Rs), dx, dt)
    P = np.zeros((len(sens), nrec)); W = np.zeros((len(sens), nrec))
    i0, i1, j0, j1 = L_pml, Nz - L_pml, L_pml, Nx - L_pml                     # regiao fisica (sem PML) guardada para o video
    nzs = (i1 - i0 + SNAP_DEC - 1) // SNAP_DEC; nxs = (j1 - j0 + SNAP_DEC - 1) // SNAP_DEC
    snap = np.zeros((nsnap, nzs, nxs), dtype=np.float32)
    dp = ctypes.POINTER(ctypes.c_double); ip = ctypes.POINTER(ctypes.c_int); fp = ctypes.POINTER(ctypes.c_float)
    pr = [une(v) for v in (sx, sxh, sz, szh)]; s32 = np.ascontiguousarray(sens, dtype=np.int32)
    lib.tiro(*[m.ctypes.data_as(dp) for m in (Vp_sq, Rho, A, Fx, Fz)], ctypes.c_int(Nz), ctypes.c_int(Nx), *[m.ctypes.data_as(dp) for m in pr],
             ctypes.c_int(L_pml), ctypes.c_int(Nx - L_pml), ctypes.c_int(Nz - L_pml), ctypes.c_int(L_pml), ctypes.c_double(dx), ctypes.c_double(dt),
             ctypes.c_int(nsteps), ctypes.c_int(n_rec), ctypes.c_double(T0), ctypes.c_double(S_SRC), ctypes.c_int(Z_SRC + L_pml), ctypes.c_int(Z_REG + L_pml),
             s32.ctypes.data_as(ip), ctypes.c_int(len(sens)), P.ctypes.data_as(dp), W.ctypes.data_as(dp), ctypes.c_int(nrec),
             srcw.ctypes.data_as(dp), snap.ctypes.data_as(fp), ctypes.c_int(nsnap), np.ascontiguousarray(snap_steps, dtype=np.int32).ctypes.data_as(ip),
             ctypes.c_int(i0), ctypes.c_int(i1), ctypes.c_int(j0), ctypes.c_int(j1), ctypes.c_int(SNAP_DEC))
    vwin = Vs[i0:i1:SNAP_DEC, j0:j1:SNAP_DEC].astype(np.float32)
    return k, P, W, snap, vwin, (time.time() - t_ini) / 60


if __name__ == '__main__':
    arq = sys.argv[1] if len(sys.argv) > 1 else 'marmousi_matrizes.mat'
    sel = sys.argv[2] if len(sys.argv) > 2 else ':'
    saida = sys.argv[3] if len(sys.argv) > 3 else 'dados_fd2d.npz'
    compila()
    d = sio.loadmat(arq); dx0 = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    Vm = une(gaussian_filter(np.asarray(d['Vp'], float), SIG)[:NI][::DECIM, ::DECIM])
    Rm = une(gaussian_filter(np.asarray(d['Rho'], float), SIG)[:NI][::DECIM, ::DECIM])
    dx = dx0 * DECIM; idx_col = int(round(DX_COL / dx)); idx_sens = int(round(DX_SENS / dx))
    cols = np.arange(0, Vm.shape[1], idx_col)
    a = [int(v) if v else None for v in (sel.split(':') + ['', '', ''])[:3]]
    ks = list(range(len(cols)))[slice(*a)]
    L_pml = int(round(L_PML_M / dx)); marg = int(round(MARG_M / dx)); hw = (N_SENS // 2) * idx_sens + marg + L_pml
    dt_cfl = dx / (float(Vm.max()) * np.sqrt(2.0)); n_rec = int(np.ceil(DT_TAU / (CFL * dt_cfl))); dt = DT_TAU / n_rec
    nsteps = n_rec * int(round(T_REC / DT_TAU)); nrec = nsteps // n_rec + 1; ns_rec = int(T_REC / TS)
    t_snap = np.arange(SNAP_DT, T_REC - 0.05, SNAP_DT)
    snap_steps = np.round(t_snap / dt).astype(np.int32)
    Vpad = np.pad(Vm, ((L_pml, L_pml), (hw, hw)), mode='edge'); Rpad = np.pad(Rm, ((L_pml, L_pml), (hw, hw)), mode='edge')
    Nz = Vpad.shape[0]; Nx = 2 * hw + 1
    sx, sxh, sz, szh = perfis(Nz, Nx, L_pml, dx, float(Vpad.max()))
    sens = hw + (np.arange(N_SENS) - N_SENS // 2) * idx_sens
    w = np.exp(-0.5 * ((np.arange(Nx) - hw) * dx / SIGX_M) ** 2); srcw = np.ascontiguousarray(w / w.sum())
    nproc = cpu_count()
    print(f'{len(ks)} perfis, 1 por nucleo | dominio por tiro {Nz}x{Nx} | dx {dx} m | dt {dt*1e6:.0f} us | {nsteps} passos | {N_SENS} sensores | T_REC {T_REC:g} s', flush=True)
    print(f'Usando {nproc} nucleos', flush=True)
    tar = [(k, Vpad[:, cols[k]:cols[k] + Nx], Rpad[:, cols[k]:cols[k] + Nx], hw, L_pml, dx, dt, nsteps, n_rec, nrec, sens, sx, sxh, sz, szh, srcw, snap_steps) for k in ks]
    t0_ = time.time(); res = []
    with Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(um_perfil, tar)):
            res.append(r)
            print(f'perfil {i+1}/{len(tar)} concluido (coluna {r[0]}, x = {cols[r[0]]*dx:.0f} m) | {r[5]:.1f} min o tiro | {(time.time()-t0_)/60:.1f} min no total', flush=True)
    res.sort(key=lambda r: r[0])
    P_sens = np.array([reamostra(r[1], ns_rec) for r in res]).astype(np.float32)
    W_sens = np.array([reamostra(r[2], ns_rec) for r in res]).astype(np.float32)
    Nf = 1 << int(np.ceil(np.log2(4 * ns_rec))); ns = int(round(T_TOTAL / TS))
    np.savez(saida, P_sens=P_sens, W_sens=W_sens, Vp_real=Vm[:, cols[ks]], Rho_real=Rm[:, cols[ks]], dx=dx, dz=dx, z_reg=Z_REG, dx_col=DX_COL,
             dt_rec=DT_TAU, Ts=TS, nt=2 * ns + 4, N_sens=N_SENS, dx_sens=DX_SENS, Nf=Nf, tempo_alinhado=1, x0=cols[ks[0]] * dx, s_src=S_SRC, t0=T0, sigx=SIGX_M)
    base = os.path.splitext(saida)[0]
    np.savez_compressed(base + '_snaps.npz', snap=np.array([r[3] for r in res]).astype(np.float16), vwin=np.array([r[4] for r in res]).astype(np.float16),
                        t_snap=snap_steps * dt, snap_dec=SNAP_DEC, dx=dx, x_centro=cols[ks] * dx, hw_fis=hw - L_pml, idx_sens=idx_sens,
                        z_src=Z_SRC, z_reg=Z_REG, perfis=np.array(ks))
    print('Dados salvos:', W_sens.shape, f'| {(time.time()-t0_)/60:.1f} min | snapshots em {base}_snaps.npz')