# =====================================================================================================================================
# VARREDURA DE PARAMETROS - GERADOR.   Rode:   python gera_varredura.py          (ou so ver a lista e o custo:   DRY=1 python gera_varredura.py)
# E' o gerador ORIGINAL (dados_fd2d.py: mesmo FD 2D + PML, mesma malha, mesmo pulso, mesmos 341 perfis a cada 50 m, mesmo registro), apenas repetido para cada combinacao de 3 listas:
#     N_LISTA   numero de sensores (impar)                 padrao 11,21,31,61,121
#     DX_LISTA  espacamento entre sensores (m)             padrao 50,100,150,300,600,1200   (multiplos de 25 m)
#     SIG_LISTA largura da fonte gaussiana em x, sigma (m)  padrao 200,400,600,800
# Combinacoes com abertura (N-1)*DX maior que SPAN_MAX_KM (padrao 18 km = +-9 km, o maximo que o modelo de 17 km suporta, como no original) sao ignoradas.
# Cada combinacao gera UM arquivo:   varredura/dados_fd2d_N<sensores>_dx<espacamento>_s<sigma>.npz      ex.: varredura/dados_fd2d_N31_dx600_s600.npz   (31 sensores, 600 m, fonte de 600 m = o caso original)
# O arquivo guarda os dados (P_sens, W_sens), o meio verdadeiro e os parametros (N, DX, sigma da fonte...): a inversao so recebe o arquivo.
# Retomavel (o que ja existe e' pulado). As duas combinacoes de referencia (31 x 600 s600 e 61 x 300 s400) sao geradas primeiro.
# Opcoes: MAT (marmousi_matrizes.mat) | PERFIS=ini:fim:passo (padrao ':' = todos os 341 perfis; so para testes) | SNAPS=1 (grava tambem os quadros do video, *_snaps.npz: pesado, padrao desligado) | FINO=1 (malha fina do original)
# =====================================================================================================================================
import sys, os, time, ctypes, subprocess
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter, uniform_filter1d
from multiprocessing import Pool, cpu_count

# ---------------------------------------------------------------------------------------------
# GERADOR FD 2D + PML, tiro pontual com janela de sensores que anda pelo Marmousi (e dos snapshots para o video).
#
# Para cada perfil k (uma coluna a cada 50 m): recorta do Marmousi suavizado REAL a faixa em torno da coluna (janela de N_SENS = 31 sensores,
# espacados de DX_SENS = 600 m, +-9 km, mais margem e PML), coloca uma fonte gaussiana (pulso gaussiano de pressao no tempo, gaussiana LARGA de
# 600 m em x; com abertura de +-9 km, sigma de 0,6 a 2,4 km da a mesma acuracia e o borrado lateral acompanha sigma) no CENTRO da janela, perto do topo, e propaga a onda acustica 2D (densidade variavel) com PML nos quatro lados (inclusive o topo,
# acima do plano de registro, sem superficie livre). Os 31 sensores gravam P e W no plano entre as linhas Z_REG e Z_REG+1.
# Por que abertura larga: a impedancia absoluta depende das baixas frequencias, cuja zona de Fresnel e de varios km; com +-750 m o canal
# k=0 (media dos sensores) fica contaminado e a inversao falha abaixo da agua. A malha lateral e grossa (HX_M = 25 m; dz = 2,5 m), pois a fonte
# larga so excita numeros de onda baixos: o resultado e identico ao da malha fina e ~20x mais barato.
# Cada perfil e um tiro independente (um por nucleo); o campo de pressao de cada janela tambem e guardado (poucos instantes, decimado)
# para o video (video_fd2d.py).
#
# Saidas: dados_fd2d_N<sensores>_dx<espacamento>.npz (P_sens, W_sens: n_perfis x N x ns, mais o meio real; ex.: dados_fd2d_N31_dx600.npz) e *_snaps.npz (campo para o video)
# Uso:    python gera_fd2d.py [marmousi_matrizes.mat] [ini:fim:passo] [saida.npz]      (exemplo de subconjunto: 40:60:1)
# Arquivo unico: o laco em C esta embutido aqui (CODIGO_C) e e compilado sozinho (precisa de gcc).
# ---------------------------------------------------------------------------------------------
FINO = int(os.environ.get('FINO', 0))          # FINO=1: banda ate ~100 Hz (dz = 1,25 m, dt de registro 2,25 ms, pulso de 4 ms); FINO=0: banda ate ~50 Hz
DECIM = 1 if FINO else 2; NI = 2800; SIG = 3.0  # malha do FD: dz = 1,25 * DECIM m; 2800 linhas do modelo (3,5 km)
Z_REG = 8 * (3 - DECIM); Z_SRC = 4 * (3 - DECIM)   # plano de registro (20 m) entre as linhas Z_REG e Z_REG+1; fonte a 10 m
DT_TAU = 2.25e-3 if FINO else 4.5e-3; TS = 2 * DT_TAU; T_TOTAL = 4.0
DX_COL = 50.0; N_SENS = int(os.environ.get('N_SENS', 31)); DX_SENS = float(os.environ.get('DX_SENS', 600.0))     # perfis a cada 50 m; 31 sensores a cada 600 m (abertura de +-9 km: ondas de baixa frequencia precisam de abertura larga)
S_SRC = 4e-3 if FINO else 8e-3; T0 = 0.06; SIGX_M = float(os.environ.get('SIGX_M', 600.0))       # pulso gaussiano exp(-((t-T0)/S_SRC)^2) no tempo; gaussiana em x (desvio de 600 m; aberta em +-9 km pelos sensores), centrada na janela
L_PML_M = 150.0; LPMLX_M = float(os.environ.get('LPMLX_M', 400.0)); HX_M = float(os.environ.get('HX_M', 25.0)); MARG_M = float(os.environ.get('MARG_M', 75.0))                  # largura da PML e margem alem do ultimo sensor (m)
CFL = 0.75
T_REC = 4.5                                     # tempo gravado (s): a inversao usa 4 s; 4,5 s deixa folga para o filtro da reamostragem (Marmousi: ida e volta ate 3,5 km = 2,7 a 3,2 s)
SNAP_DEC = 8 * (3 - DECIM); SNAP_DECX = 2; SNAP_DT = 0.1                # snapshots do video: a cada 8 celulas (20 m), de 0,1 em 0,1 s ao longo de todo o registro (45 quadros)
AQUI = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(AQUI, 'libtiro.so'); FONTE = os.path.join(AQUI, 'libtiro.c')

# Laco de tempo de UM tiro, em C (muito mais rapido que Python). Compilado automaticamente com gcc na primeira execucao.
CODIGO_C = r'''#include <math.h>
#include <stdlib.h>
#include <string.h>
#define IX(i,j) ((size_t)(i)*Nx+(j))
/* Um tiro 2D: fonte gaussiana em z_src (espalhada em x por srcw), registro de P e W em 'ns' sensores no plano z_reg|z_reg+1.
   PML em forma de fluxo (esquerda, direita, fundo e topo). snap: copia decimada do campo P nos passos snap_steps[0..nsnap-1] (crescentes; para o video). */
void tiro(const double*Vp_sq,const double*Rho,const double*A,const double*Fx,const double*Fz,int Nz,int Nx,
 const double*sx,const double*sxh,const double*sz,const double*szh,int jl,int jr,int ib,int it,double hx,double dz,double dt,
 int nsteps,int n_rec,double t0,double s,int z_src,int z_reg,const int*sens,int ns,double*Pout,double*Wout,int nrec,
 const double*srcw,float*snap,int nsnap,const int*snap_steps,int s_i0,int s_i1,int s_j0,int s_j1,int s_dec,int s_decx){
  size_t N=(size_t)Nz*Nx;
  double*U0=calloc(N,8),*U1=calloc(N,8),*U2=calloc(N,8),*Qx=calloc(N,8),*Qz=calloc(N,8),*Qxo=calloc(N,8),*Qzo=calloc(N,8);
  double*wprev=calloc(ns,8),*rf=calloc(ns,8); int fs=0;
  int nzs=(s_i1-s_i0+s_dec-1)/s_dec, nxs=(s_j1-s_j0+s_decx-1)/s_decx; double cx=dt*dt/(hx*hx), cz=dt*dt/(dz*dz);
  for(int k=0;k<ns;k++) rf[k]=0.5*(Rho[IX(z_reg,sens[k])]+Rho[IX(z_reg+1,sens[k])]);
  int R[4][4]={{0,Nz,0,jl+3},{0,Nz,jr-3,Nx},{ib-3,Nz,jl+3,jr-3},{0,it+3,jl+3,jr-3}};
  for(int n=1;n<=nsteps;n++){
    for(int r=0;r<4;r++){
      int i0=R[r][0],i1=R[r][1],j0=R[r][2],j1=R[r][3];
      int ia=i0<1?1:i0, ib_=i1<Nz-1?i1:Nz-1, jb=j1<Nx-1?j1:Nx-1;
      for(int i=ia;i<ib_;i++) for(int j=j0;j<jb;j++){
        double d=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])/hx, a=sxh[j]*dt/2;
        Qxo[IX(i,j)]=Qx[IX(i,j)]; Qx[IX(i,j)]=((1-a)*Qx[IX(i,j)]-dt*(sxh[j]-sz[i])*d)/(1+a);}
      int ib2=i1<Nz-1?i1:Nz-1, ja2=j0<1?1:j0;
      for(int i=i0;i<ib2;i++) for(int j=ja2;j<j1;j++){
        double d=Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])/dz, a=szh[i]*dt/2;
        Qzo[IX(i,j)]=Qz[IX(i,j)]; Qz[IX(i,j)]=((1-a)*Qz[IX(i,j)]-dt*(szh[i]-sx[j])*d)/(1+a);}
    }
    for(int i=1;i<Nz-1;i++) for(int j=1;j<Nx-1;j++){
      double lx=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])-Fx[IX(i,j-1)]*(U1[IX(i,j)]-U1[IX(i,j-1)]);
      double lz=Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])-Fz[IX(i-1,j)]*(U1[IX(i,j)]-U1[IX(i-1,j)]);
      U2[IX(i,j)]=2*U1[IX(i,j)]-U0[IX(i,j)]+A[IX(i,j)]*(cx*lx+cz*lz);}
    for(int r=0;r<4;r++){
      int i0=R[r][0],i1=R[r][1],j0=R[r][2],j1=R[r][3];
      int iu0=i0<1?1:i0, iu1=i1<Nz-1?i1:Nz-1, ju0=j0<1?1:j0, ju1=j1<Nx-1?j1:Nx-1;
      for(int i=iu0;i<iu1;i++) for(int j=ju0;j<ju1;j++){
        double lx=Fx[IX(i,j)]*(U1[IX(i,j+1)]-U1[IX(i,j)])-Fx[IX(i,j-1)]*(U1[IX(i,j)]-U1[IX(i,j-1)]);
        double lz=Fz[IX(i,j)]*(U1[IX(i+1,j)]-U1[IX(i,j)])-Fz[IX(i-1,j)]*(U1[IX(i,j)]-U1[IX(i-1,j)]);
        double dqx=0.5*(Qx[IX(i,j)]+Qxo[IX(i,j)]-Qx[IX(i,j-1)]-Qxo[IX(i,j-1)])/hx;
        double dqz=0.5*(Qz[IX(i,j)]+Qzo[IX(i,j)]-Qz[IX(i-1,j)]-Qzo[IX(i-1,j)])/dz;
        double op=Rho[IX(i,j)]*(lx/(hx*hx)+lz/(dz*dz)+dqx+dqz);
        double al=sx[j]+sz[i], be=sx[j]*sz[i];
        U2[IX(i,j)]=(2*U1[IX(i,j)]-(1-al*dt/2)*U0[IX(i,j)]+dt*dt*(Vp_sq[IX(i,j)]*op-be*U1[IX(i,j)]))/(1+al*dt/2);}
    }
    for(int j=0;j<Nx;j++) U2[IX(0,j)]=0;
    /* fonte: pulso gaussiano em P (plano), forcamento = dt^2 g'(t) espalhado em x por srcw */
    double u=(n*dt-t0)/s, sv=dt*dt*(-2*u/s)*exp(-u*u)/s;
    for(int j=1;j<Nx-1;j++) if(srcw[j]!=0.0) U2[IX(z_src,j)]+=sv*srcw[j];
    for(int k=0;k<ns;k++){int j=sens[k];
      double wn=wprev[k]-dt*(U2[IX(z_reg+1,j)]-U2[IX(z_reg,j)])/(dz*rf[k]);
      if(n%n_rec==0){int idx=n/n_rec; if(idx<nrec){Pout[(size_t)k*nrec+idx]=0.5*(U2[IX(z_reg,j)]+U2[IX(z_reg+1,j)]); Wout[(size_t)k*nrec+idx]=0.5*(wprev[k]+wn);}}
      wprev[k]=wn;}
    if(snap && fs<nsnap && n==snap_steps[fs]){
      for(int ii=0;ii<nzs;ii++) for(int jj=0;jj<nxs;jj++) snap[(size_t)fs*nzs*nxs+(size_t)ii*nxs+jj]=(float)U2[IX(s_i0+ii*s_dec,s_j0+jj*s_decx)];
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


def perfil1d(N, L, h, Vmax, R=1e-4, n=3.0):
    """PML cubica de espessura L celulas de tamanho h nas duas pontas de um eixo com N celulas: (s nos nos, s nos meios)"""
    dmax = -((n + 1.0) * Vmax) / (2.0 * L * h) * np.log(R)
    d = lambda pos: 0.0 if pos < 0 else (dmax if pos > L else dmax * (pos / L) ** n)
    s = np.zeros(N); sh = np.zeros(N)
    for j in range(N):
        if j < L: s[j] = d(L - j); sh[j] = d(L - (j + 0.5))
        if j >= N - L: k = j - (N - L); s[j] = d(k + 1); sh[j] = d(k + 0.5)
    return s, sh


def coeficientes(Vp, Rho):
    """Vp^2, rho, A = Vp^2 rho, Fx = 2/(rho_j + rho_{j+1}), Fz = 2/(rho_i + rho_{i+1})"""
    Fx = np.empty_like(Rho); Fx[:, :-1] = 2.0 / (Rho[:, 1:] + Rho[:, :-1]); Fx[:, -1] = Fx[:, -2]
    Fz = np.empty_like(Rho); Fz[:-1, :] = 2.0 / (Rho[1:, :] + Rho[:-1, :]); Fz[-1, :] = Fz[-2, :]
    return Vp ** 2, Rho, Vp ** 2 * Rho, Fx, Fz


def une(a): return np.ascontiguousarray(a, dtype=np.float64)


def reamostra(X, ns_out):
    """X (..., nraw) gravado a cada DT_TAU -> a cada TS: passa-baixa ideal em 1/(2 TS) e decimacao por 2"""
    nraw = X.shape[-1]; npad = 2 * nraw                      # zeros no final: o filtro nao 'enrola' o pulso inicial sobre o fim do registro
    F = np.fft.rfft(X, npad, axis=-1); fr = np.fft.rfftfreq(npad, DT_TAU)
    F[..., fr > 1.0 / (2 * TS)] = 0.0
    return np.fft.irfft(F, npad, axis=-1)[..., :nraw][..., ::2][..., :ns_out]


def um_perfil(args):
    (k, Vs, Rs, hw, Lx, Lz, hx, dz, dt, nsteps, n_rec, nrec, sens, sx, sxh, sz, szh, srcw, snap_steps) = args; nsnap = len(snap_steps)
    t_ini = time.time(); lib = ctypes.CDLL(LIB); Nz, Nx = Vs.shape
    Vp_sq, Rho, A, Fx, Fz = coeficientes(une(Vs), une(Rs))
    P = np.zeros((len(sens), nrec)); W = np.zeros((len(sens), nrec))
    i0, i1, j0, j1 = Lz, Nz - Lz, Lx, Nx - Lx                                   # regiao fisica (sem PML) guardada para o video
    nzs = (i1 - i0 + SNAP_DEC - 1) // SNAP_DEC; nxs = (j1 - j0 + SNAP_DECX - 1) // SNAP_DECX
    snap = np.zeros((nsnap, nzs, nxs), dtype=np.float32)
    dp = ctypes.POINTER(ctypes.c_double); ip = ctypes.POINTER(ctypes.c_int); fp = ctypes.POINTER(ctypes.c_float)
    pr = [une(v) for v in (sx, sxh, sz, szh)]; s32 = np.ascontiguousarray(sens, dtype=np.int32)
    lib.tiro(*[m.ctypes.data_as(dp) for m in (Vp_sq, Rho, A, Fx, Fz)], ctypes.c_int(Nz), ctypes.c_int(Nx), *[m.ctypes.data_as(dp) for m in pr],
             ctypes.c_int(Lx), ctypes.c_int(Nx - Lx), ctypes.c_int(Nz - Lz), ctypes.c_int(Lz), ctypes.c_double(hx), ctypes.c_double(dz), ctypes.c_double(dt),
             ctypes.c_int(nsteps), ctypes.c_int(n_rec), ctypes.c_double(T0), ctypes.c_double(S_SRC), ctypes.c_int(Z_SRC + Lz), ctypes.c_int(Z_REG + Lz),
             s32.ctypes.data_as(ip), ctypes.c_int(len(sens)), P.ctypes.data_as(dp), W.ctypes.data_as(dp), ctypes.c_int(nrec),
             srcw.ctypes.data_as(dp), snap.ctypes.data_as(fp), ctypes.c_int(nsnap), np.ascontiguousarray(snap_steps, dtype=np.int32).ctypes.data_as(ip),
             ctypes.c_int(i0), ctypes.c_int(i1), ctypes.c_int(j0), ctypes.c_int(j1), ctypes.c_int(SNAP_DEC), ctypes.c_int(SNAP_DECX))
    vwin = Vs[i0:i1:SNAP_DEC, j0:j1:SNAP_DECX].astype(np.float32)
    return k, P, W, snap, vwin, (time.time() - t_ini) / 60


LISTA = lambda nome, pad, tipo: [tipo(v) for v in os.environ.get(nome, pad).split(',') if v.strip()]

N_LISTA = LISTA('N_LISTA', '121', int); DX_LISTA = LISTA('DX_LISTA', '50,100,150,300,600,1200', float); SIG_LISTA = LISTA('SIG_LISTA', '200,400,600,800', float)
SPAN_MAX = float(os.environ.get('SPAN_MAX_KM', 18.0)) * 1000; PASTA = 'varredura'; SNAPS = int(os.environ.get('SNAPS', 0)); DRY = int(os.environ.get('DRY', 0))
REF = [(31, 600.0, 600.0), (61, 300.0, 400.0)]      # geradas primeiro


def nome_arq(N, DX, SIG): return f'{PASTA}/dados_fd2d_N{N}_dx{DX:g}_s{SIG:g}'.replace('.', 'p') + '.npz'


if __name__ == '__main__':
    arq = os.environ.get('MAT', 'marmousi_matrizes.mat'); sel = os.environ.get('PERFIS', ':')
    os.makedirs(PASTA, exist_ok=True); compila()
    d = sio.loadmat(arq); dx0 = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    Vm = une(gaussian_filter(np.asarray(d['Vp'], float), SIG)[:NI][::DECIM, ::DECIM])
    Rm = une(gaussian_filter(np.asarray(d['Rho'], float), SIG)[:NI][::DECIM, ::DECIM])
    dz = dx0 * DECIM; ihx = int(round(HX_M / dz)); hx = ihx * dz                  # malha lateral grossa: celulas de hx m em x, dz m em z
    Vc = une(uniform_filter1d(Vm, ihx, axis=1, mode='nearest')[:, ::ihx]); Rc = une(uniform_filter1d(Rm, ihx, axis=1, mode='nearest')[:, ::ihx])
    cstep = int(round(DX_COL / hx)); cols = np.arange(0, Vc.shape[1], cstep)
    a = [int(v) if v else None for v in (sel.split(':') + ['', '', ''])[:3]]
    ks = list(range(len(cols)))[slice(*a)]; dx_col_arq = DX_COL * (a[2] or 1)      # espacamento real entre os perfis gerados (50 m quando sao todos)
    Lz = int(round(L_PML_M / dz)); Lx = int(round(LPMLX_M / hx)); marg = int(round(MARG_M / hx))
    dt_cfl = 1.0 / (float(Vm.max()) * np.sqrt(1.0 / hx ** 2 + 1.0 / dz ** 2)); n_rec = int(np.ceil(DT_TAU / (CFL * dt_cfl))); dt = DT_TAU / n_rec
    nsteps = n_rec * int(round(T_REC / DT_TAU)); nrec = nsteps // n_rec + 1; ns_rec = int(T_REC / TS)
    t_snap = np.arange(SNAP_DT, T_REC + 1e-9, SNAP_DT); snap_steps = np.round(t_snap / dt).astype(np.int32) if SNAPS else np.array([], dtype=np.int32)
    Nf = 1 << int(np.ceil(np.log2(4 * ns_rec))); ns = int(round(T_TOTAL / TS))
    combos = [(N, DX, SG) for N in N_LISTA for DX in DX_LISTA for SG in SIG_LISTA if N % 2 == 1 and (N - 1) * DX <= SPAN_MAX and abs(DX / hx - round(DX / hx)) < 1e-9]
    combos.sort(key=lambda c: (c not in REF, REF.index(c) if c in REF else 0))      # referencias primeiro (sort estavel: o resto mantem a ordem)
    larg = lambda c: (2 * ((c[0] // 2) * int(round(c[1] / hx)) + marg + Lx) + 1) * hx / 1000
    print(f'{len(ks)} perfis (a cada {dx_col_arq:g} m) | dz {dz} m, dx {hx} m | {len(combos)} combinacoes (N impar, abertura (N-1)*DX <= {SPAN_MAX/1000:g} km, DX multiplo de {hx:g} m)', flush=True)
    wref = larg((31, 600.0, 600.0)); tot = sum(larg(c) for c in combos if not os.path.exists(nome_arq(*c))) / wref
    for n_, c in enumerate(combos): print(f'  {n_+1:3d}/{len(combos)}  {nome_arq(*c):48s} abertura {(c[0]-1)*c[1]/1000:5.1f} km | dominio {larg(c):5.1f} km (custo {larg(c)/wref:4.2f} x o de 31x600)' + ('  (ja existe)' if os.path.exists(nome_arq(*c)) else ''))
    print(f'custo total restante = {tot:.1f} x o custo de gerar 31x600 (o tempo de cada tiro cresce com a largura do dominio; multiplique pelo tempo medido do primeiro arquivo)', flush=True)
    if DRY: sys.exit('DRY=1: nada foi gerado')
    nproc = cpu_count(); print(f'Usando {nproc} nucleos', flush=True); t_tudo = time.time(); feito = 0.0
    for i_, (N, DX, SG) in enumerate(combos):
        saida = nome_arq(N, DX, SG)
        if os.path.exists(saida): continue
        idx_sens = int(round(DX / hx)); hw = (N // 2) * idx_sens + marg + Lx
        Vpad = np.pad(Vc, ((Lz, Lz), (hw, hw)), mode='edge'); Rpad = np.pad(Rc, ((Lz, Lz), (hw, hw)), mode='edge'); Nz = Vpad.shape[0]; Nx = 2 * hw + 1
        sx, sxh = perfil1d(Nx, Lx, hx, float(Vpad.max())); sz, szh = perfil1d(Nz, Lz, dz, float(Vpad.max()))
        sens = hw + (np.arange(N) - N // 2) * idx_sens
        w = np.exp(-0.5 * ((np.arange(Nx) - hw) * hx / SG) ** 2); srcw = np.ascontiguousarray(w / w.sum())
        print(f'\n[{time.strftime("%H:%M:%S")}] ({i_+1}/{len(combos)}) {saida}: {N} sensores a {DX:g} m, fonte sigma {SG:g} m | dominio {Nz}x{Nx} | {len(ks)} perfis, 1 por nucleo | {nsteps} passos', flush=True)
        tar = [(k, Vpad[:, cols[k]:cols[k] + Nx], Rpad[:, cols[k]:cols[k] + Nx], hw, Lx, Lz, hx, dz, dt, nsteps, n_rec, nrec, sens, sx, sxh, sz, szh, srcw, snap_steps) for k in ks]
        t0_ = time.time(); res = []
        with Pool(nproc) as pool:
            for i, r in enumerate(pool.imap_unordered(um_perfil, tar)):
                res.append(r if SNAPS else r[:3] + (None, None) + r[5:])
                print(f'   perfil {i+1}/{len(tar)} concluido (coluna {r[0]}, x = {cols[r[0]]*hx:.0f} m) | {r[5]:.1f} min o tiro | {(time.time()-t0_)/60:.1f} min no total', flush=True)
        res.sort(key=lambda r: r[0])
        P_sens = np.array([reamostra(r[1], ns_rec) for r in res]).astype(np.float32); W_sens = np.array([reamostra(r[2], ns_rec) for r in res]).astype(np.float32); cf = cols[ks] * ihx
        np.savez(saida, P_sens=P_sens, W_sens=W_sens, Vp_real=Vm[:, cf], Rho_real=Rm[:, cf], dx=hx, dz=dz, z_reg=Z_REG, dx_col=dx_col_arq, dx_col_base=DX_COL,
                 dt_rec=DT_TAU, Ts=TS, nt=2 * ns + 4, N_sens=N, dx_sens=DX, Nf=Nf, tempo_alinhado=1, x0=cf[0] * dz, s_src=S_SRC, t0=T0, sigx=SG, perfis=np.array(ks))
        if SNAPS:
            np.savez_compressed(saida[:-4] + '_snaps.npz', snap=np.array([r[3] for r in res]).astype(np.float16), vwin=np.array([r[4] for r in res]).astype(np.float16), t_snap=snap_steps * dt, snap_dec=SNAP_DEC,
                                snap_decx=SNAP_DECX, dx=hx, dz=dz, x_centro=cf * dz, hw_fis=hw - Lx, idx_sens=idx_sens, z_src=Z_SRC, z_reg=Z_REG, perfis=np.array(ks))
        feito += larg((N, DX, SG)) / wref; dec = (time.time() - t_tudo) / 60; rest = sum(larg(c) for c in combos if not os.path.exists(nome_arq(*c))) / wref
        print(f'   SALVO {saida} {W_sens.shape} | {(time.time()-t0_)/60:.1f} min | total {dec/60:.1f} h | faltam ~{rest:.1f} x o custo de 31x600 (estimativa: ~{dec/max(feito,1e-9)*rest/60:.1f} h)', flush=True)
    print(f'\nPRONTO em {(time.time()-t_tudo)/3600:.2f} h. Proximo passo:  python inversao_varredura.py')