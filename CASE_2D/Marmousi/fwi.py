# -*- coding: utf-8 -*-
# FWI (refinamento 2D) partindo do resultado do layer peeling. Etapa 2 do metodo.
#
# Modelo: UM campo, Z(x,z) = impedancia. c e rho saem de Z por Gardner (rho = a c^b), exceto na agua (congelada). Parametro: m = ln Z.
# Fisica: a MESMA equacao e o MESMO esquema de diferencas finitas do gerador (fwi_geracao.py): U_tt = A div(rho^-1 grad U), PML em fluxo,
# fonte gaussiana no centro da janela de N sensores, registro de P e W no plano z_reg. Cada janela = um tiro; o modelo e UM so (compartilhado).
# Funcional: J = 1/2 sum_tiros,sensores || B ( R d_sim - d_obs ) ||^2, com d = (P, Zw W); R = o mesmo passa-baixa/decimacao do gerador;
#            B = filtro zero-fase da banda atual (continuacao em frequencia).
# Gradiente: adjunto DISCRETO do nucleo (a PML entra como no direto, em tempo reverso). Campo direto guardado so no bloco a atualizar.
#
# Uso:  python fwi.py marmousi_matrizes.mat dados_obs.npz modelo_inicial.npz [saida_prefixo]   (saida: <prefixo>_modelo.npz; padrao 03_fwi_<nome dos dados>)
#       dados_obs.npz: saida de fwi_geracao.py (de preferencia gerada com DZ_FINO=1, malha mais fina que a da inversao: evita o 'crime inverso')
#       modelo_inicial.npz: saida de fwi_inversao.py (*_modelo.npz): Zd (profundidade x perfil), x0, dx_col, dz
# Variaveis de ambiente (opcionais): BANDAS="8,12,16,20,25" (Hz, passa-baixa de cada etapa), ITER=15 (por banda), R0_M=profundidade inicial do bloco (m, padrao: fundo do mar),
#   Opcoes de reparametrizacao (PARAM=z): SUAV_M="200,80" (suavizacao multiescala do gradiente por banda), PRECOND_P=0.5 (equalizacao em profundidade; PRECOND_MODO=g|h), PRECOND_EPS, ESCALA_M
#   PARAM = z (padrao: so Z, c por Gardner) | rel (so Z, c = f(Z) calibrada em pocos: POCOS_KM) | zc (Z e c independentes; CTOL, C_SIGX, C_SIGZ, C_ESCALA).   DIST_KM = (opcional) so usa tiros a ate DIST_KM km do bloco.   X0_KM,X1_KM = faixa em x do bloco atualizado, TIROS="passo" (usa 1 de cada 'passo' tiros), SK (decimacao em tempo do campo guardado), NPROC.
#   Malha do simulador = a do gerador com as mesmas variaveis (DZ_FINO=1 -> dz = 1,25 m, necessario para bandas acima de ~25 Hz).
import os, sys, time, ctypes, subprocess
import numpy as np
from multiprocessing import cpu_count, get_context
import scipy.io as sio
from scipy.ndimage import gaussian_filter, uniform_filter1d, gaussian_filter1d
import fwi_geracao as G

AQUI = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(AQUI, 'libfwi.so'); FONTE = os.path.join(AQUI, 'libfwi.c')
GARDNER_A, GARDNER_B = 281.0, 0.265; AGUA_Z, AGUA_C = 2.0e6, 1500.0; C_MIN, C_MAX = 1000.0, 5100.0; Z_LIM = (2.1e6, 2.5e7)
Z_W = 1.5e6                    # peso de W (P e Z_W*W tem a mesma ordem)

CODIGO_C = r'''#include <math.h>
#include <stdlib.h>
#include <string.h>
#define IX(i,j) ((size_t)(i)*Nx+(j))
/* mode 0: direto (fonte gaussiana, registra P,W brutos, guarda U no bloco [bi0,bi1)x[bj0,bj1) a cada sk passos em S[q]).
   mode 1: adjunto: mesmo esquema em tempo reverso; injeta A*Qinj[k][linha][n_fisico] nos nos (z_reg, z_reg+1) dos sensores;
           acumula o gradiente discreto em GA (dJ/dA), GFx, GFz (dJ/dFx, dJ/dFz nas faces) no interior do bloco. */
void fwi_run(int mode,const double*Vp_sq,const double*Rho,const double*A,const double*Fx,const double*Fz,int Nz,int Nx,
 const double*sx,const double*sxh,const double*sz,const double*szh,int jl,int jr,int ib,int it,double hx,double dz,double dt,
 int nsteps,int n_rec,double t0,double s,int z_src,int z_reg,const int*sens,int ns,double*Pout,double*Wout,int nrec,
 const double*srcw,float*S,int sk,int bi0,int bi1,int bj0,int bj1,const double*Qinj,double*GA,double*GFx,double*GFz){
  size_t N=(size_t)Nz*Nx;
  double*U0=calloc(N,8),*U1=calloc(N,8),*U2=calloc(N,8),*Qx=calloc(N,8),*Qz=calloc(N,8),*Qxo=calloc(N,8),*Qzo=calloc(N,8);
  double*wprev=calloc(ns,8),*rf=calloc(ns,8); double cx=dt*dt/(hx*hx), cz=dt*dt/(dz*dz);
  int bnx=bj1-bj0, bnz=bi1-bi0; size_t bn=(size_t)bnz*bnx;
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
    if(mode==0){
      double u=(n*dt-t0)/s, sv=dt*dt*(-2*u/s)*exp(-u*u)/s;
      for(int j=1;j<Nx-1;j++) if(srcw[j]!=0.0) U2[IX(z_src,j)]+=sv*srcw[j];
      for(int k=0;k<ns;k++){int j=sens[k];
        double wn=wprev[k]-dt*(U2[IX(z_reg+1,j)]-U2[IX(z_reg,j)])/(dz*rf[k]);
        if(n%n_rec==0){int idx=n/n_rec; if(idx<nrec){Pout[(size_t)k*nrec+idx]=0.5*(U2[IX(z_reg,j)]+U2[IX(z_reg+1,j)]); Wout[(size_t)k*nrec+idx]=0.5*(wprev[k]+wn);}}
        wprev[k]=wn;}
      if(S && n%sk==0){ size_t q=(size_t)(n/sk); float*Sq=S+q*bn;
        for(int i=0;i<bnz;i++) for(int j=0;j<bnx;j++) Sq[(size_t)i*bnx+j]=(float)U2[IX(bi0+i,bj0+j)]; }
    } else {
      int nn=nsteps+1-n;      /* instante fisico correspondente */
      for(int k=0;k<ns;k++){int j=sens[k];
        U2[IX(z_reg,j)]+=A[IX(z_reg,j)]*Qinj[((size_t)k*2+0)*(nsteps+1)+nn];
        U2[IX(z_reg+1,j)]+=A[IX(z_reg+1,j)]*Qinj[((size_t)k*2+1)*(nsteps+1)+nn];}
      int m1=nn-1;
      if(m1>=sk && m1%sk==0 && m1+sk<=nsteps){
        size_t q=(size_t)(m1/sk); const float*S0=S+(q-1)*bn,*S1=S+q*bn,*S2=S+(q+1)*bn;
        for(int i=1;i<bnz-1;i++) for(int j=1;j<bnx-1;j++){
          size_t a=(size_t)i*bnx+j; double nu=U2[IX(bi0+i,bj0+j)], Aij=A[IX(bi0+i,bj0+j)];
          GA[a]+=nu*((double)S2[a]-2.0*S1[a]+S0[a])/(sk*Aij*Aij);
          if(j<bnx-2){ double dn=U2[IX(bi0+i,bj0+j+1)]-nu; GFx[a]+=-cx*sk*dn*((double)S1[a+1]-S1[a]); }
          if(i<bnz-2){ double dn=U2[IX(bi0+i+1,bj0+j)]-nu; GFz[a]+=-cz*sk*dn*((double)S1[a+bnx]-S1[a]); }
        }
      }
    }
    double*tmp=U0;U0=U1;U1=U2;U2=tmp;
  }
  free(U0);free(U1);free(U2);free(Qx);free(Qz);free(Qxo);free(Qzo);free(wprev);free(rf);
}
'''


def compila():
    if not os.path.exists(LIB) or not os.path.exists(FONTE) or open(FONTE).read() != CODIGO_C:
        open(FONTE, 'w').write(CODIGO_C)
        subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', LIB, FONTE, '-lm'])


# ---------------------------------------------------------------- petrofisica (Gardner) e derivadas em relacao a m = ln Z
REL = None      # None: Gardner | (ln Z, ln c) tabelados: relacao c = f(Z) calibrada em "pocos" (PARAM=rel)


def gardner(Z):
    """c, rho a partir de Z (Gardner, ou a relacao tabelada REL); agua (Z < AGUA_Z): c = 1500, rho = Z/c"""
    if REL is None: c = np.clip((Z / GARDNER_A) ** (1.0 / (1.0 + GARDNER_B)), C_MIN, C_MAX); rho = GARDNER_A * c ** GARDNER_B
    else: c = np.clip(np.exp(np.interp(np.log(Z), REL[0], REL[1])), C_MIN, C_MAX); rho = Z / c
    ag = Z < AGUA_Z; return np.where(ag, AGUA_C, c), np.where(ag, Z / AGUA_C, rho)


def inclinacao(Z):
    """s = d ln c / d ln Z (Gardner: 1/(1+b)); usada na regra da cadeia do gradiente"""
    if REL is None: return np.full(Z.shape, 1.0 / (1.0 + GARDNER_B))
    u = np.log(Z); k = np.clip(np.searchsorted(REL[0], u) - 1, 0, len(REL[0]) - 2); s = (REL[1][k + 1] - REL[1][k]) / (REL[0][k + 1] - REL[0][k])
    return np.where((u < REL[0][0]) | (u > REL[0][-1]), 0.0, s)


def carrega_relacao(c, pocos_km, nb=100):
    """calibra c = f(Z) nos 'pocos' (colunas do modelo verdadeiro nas posicoes pocos_km): medianas de ln c em nb faixas de Z, suavizadas e monotonicas"""
    Vc, hx = c['Vc'], c['hx']; Zt = Vc * c['Rc']; cols = sorted(set(min(max(int(round(x * 1000 / hx)), 0), Zt.shape[1] - 1) for x in pocos_km))
    z = Zt[:, cols].ravel(); v = Vc[:, cols].ravel(); m = z > AGUA_Z; z, v = np.log(z[m]), np.log(v[m]); q = np.quantile(z, np.linspace(0, 1, nb + 1)); i = np.clip(np.searchsorted(q, z) - 1, 0, nb - 1)
    zc = np.array([np.median(z[i == k]) for k in range(nb) if (i == k).sum() >= 5]); lc = np.array([np.median(v[i == k]) for k in range(nb) if (i == k).sum() >= 5])
    lc = np.convolve(np.pad(lc, 2, mode='edge'), np.ones(5) / 5, mode='valid'); lc = np.maximum.accumulate(lc); zc, iu = np.unique(zc, return_index=True)
    return zc, lc[iu]


# ---------------------------------------------------------------- operadores de dados: R (passa-baixa + decimacao do gerador), sua transposta e o filtro de banda B
def Rop(X, ns_out): return G.reamostra(X, ns_out)


def RTop(Y, nraw):
    z = np.zeros(Y.shape[:-1] + (nraw,)); idx = np.arange(0, nraw, 2)[:Y.shape[-1]]; z[..., idx] = Y[..., :len(idx)]
    npad = 2 * nraw; F = np.fft.rfft(z, npad, axis=-1); fr = np.fft.rfftfreq(npad, G.DT_TAU); F[..., fr > 1.0 / (2 * G.TS)] = 0.0
    return np.fft.irfft(F, npad, axis=-1)[..., :nraw]


def Bop(X, fmax, fmin=1.5, Ts=None):
    """filtro zero-fase (simetrico): plano ate fmax-3 Hz, cai a zero em fmax (cos^2); sobe de fmin/2 a fmin (remove deriva da integral de W)"""
    Ts = Ts or G.TS; n = X.shape[-1]; npad = 2 * int(2 ** np.ceil(np.log2(n))); f = np.fft.rfftfreq(npad, Ts)
    lp = np.where(f <= fmax - 3, 1.0, np.where(f >= fmax, 0.0, np.cos(0.5 * np.pi * (f - (fmax - 3)) / 3.0) ** 2))
    hp = np.where(f >= fmin, 1.0, np.where(f <= fmin / 2, 0.0, np.sin(0.5 * np.pi * (f - fmin / 2) / (fmin / 2)) ** 2))
    return np.fft.irfft(np.fft.rfft(X, npad, axis=-1) * (lp * hp), npad, axis=-1)[..., :n]


# ---------------------------------------------------------------- contexto global (herdado pelos processos por fork)
CTX = {}


def monta_ctx(arq_mat, obs, SK=None):
    """malha do simulador (a mesma do gerador, na DECIM atual), geometria das janelas e dados observados"""
    d = sio.loadmat(arq_mat); dx0 = float(np.squeeze(d['dx'])) if 'dx' in d else 1.25
    Vm = G.une(gaussian_filter(np.asarray(d['Vp'], float), G.SIG)[:G.NI][::G.DECIM, ::G.DECIM]); Rm = G.une(gaussian_filter(np.asarray(d['Rho'], float), G.SIG)[:G.NI][::G.DECIM, ::G.DECIM])
    dz = dx0 * G.DECIM; ihx = int(round(G.HX_M / dz)); hx = ihx * dz
    Vc = G.une(uniform_filter1d(Vm, ihx, axis=1, mode='nearest')[:, ::ihx]); Rc = G.une(uniform_filter1d(Rm, ihx, axis=1, mode='nearest')[:, ::ihx])
    N = int(obs['N_sens']); dxs = float(obs['dx_sens']); idx_sens = int(round(dxs / hx)); cstep = int(round(G.DX_COL / hx))
    Lz = int(round(G.L_PML_M / dz)); Lx = int(round(G.LPMLX_M / hx)); marg = int(round(G.MARG_M / hx)); hw = (N // 2) * idx_sens + marg + Lx
    dt_cfl = 1.0 / (float(Vm.max()) * np.sqrt(1.0 / hx ** 2 + 1.0 / dz ** 2)); n_rec = int(np.ceil(G.DT_TAU / (G.CFL * dt_cfl))); dt = G.DT_TAU / n_rec
    nsteps = n_rec * int(round(G.T_REC / G.DT_TAU)); nrec = nsteps // n_rec + 1; ns_rec = int(G.T_REC / G.TS)
    Nz = Vc.shape[0] + 2 * Lz; Nx = 2 * hw + 1
    sx, sxh = G.perfil1d(Nx, Lx, hx, float(Vc.max())); sz, szh = G.perfil1d(Nz, Lz, dz, float(Vc.max()))
    sens = hw + (np.arange(N) - N // 2) * idx_sens
    sigx = float(obs['sigx']); w = np.exp(-0.5 * ((np.arange(Nx) - hw) * hx / sigx) ** 2); srcw = np.ascontiguousarray(w / w.sum() * (2.5 / dz))
    perfis = np.asarray(obs['perfis']) if 'perfis' in obs.files else np.arange(obs['P_sens'].shape[0])
    CTX.update(dict(Vc=Vc, Rc=Rc, dz=dz, hx=hx, ihx=ihx, N=N, idx_sens=idx_sens, cstep=cstep, Lz=Lz, Lx=Lx, hw=hw, dt=dt, n_rec=n_rec, nsteps=nsteps, nrec=nrec,
                   ns_rec=ns_rec, Nz=Nz, Nx=Nx, sx=sx, sxh=sxh, sz=sz, szh=szh, sens=sens, srcw=srcw, t0=float(obs['t0']), s_src=float(obs['s_src']),
                   cols=perfis * cstep, Pobs=obs['P_sens'].astype(float), Wobs=obs['W_sens'].astype(float), Zreg=G.Z_REG, Zsrc=G.Z_SRC))
    fmax_est = 25.0; CTX['SK'] = SK or max(1, int(1.0 / (12.0 * fmax_est * dt)))     # Delta_t guardado <= 1/(12 fmax)
    return CTX


def janela_bloco(k, blk):
    """bloco global (R0,R1,C0,C1) -> coordenadas da janela do tiro k (recortado a regiao fisica); None se nao cobre"""
    c = CTX; R0, R1, C0, C1 = blk; g0 = c['cols'][k] - c['hw']
    j0 = max(C0 - g0, c['Lx'] + 2); j1 = min(C1 - g0, c['Nx'] - c['Lx'] - 2)
    if j1 - j0 < 3: return None
    return (R0 + c['Lz'], R1 + c['Lz'], j0, j1), g0


def um_tiro(args):
    """J e gradiente d J / d m (m = ln Z) restritos ao bloco, de UM tiro. args = (k, Zfull, blk, fmax, so_J)"""
    k, Zfull, blk, fmax, so_J = args[:5]; Cfull = args[5] if len(args) > 5 else None      # Cfull=None: c por Gardner (so Z); com Cfull: c e Z independentes (rho = Z/c)
    c = CTX; lib = ctypes.CDLL(LIB); Lz, hw, Nx, Nz, N = c['Lz'], c['hw'], c['Nx'], c['Nz'], c['N']
    Zp = np.pad(Zfull, ((Lz, Lz), (hw, hw)), mode='edge'); Zw = Zp[:, c['cols'][k]:c['cols'][k] + Nx]
    if Cfull is None: cc, rho = gardner(Zw)
    else: Cw = np.pad(Cfull, ((Lz, Lz), (hw, hw)), mode='edge')[:, c['cols'][k]:c['cols'][k] + Nx]; cc = np.where(Zw < AGUA_Z, AGUA_C, Cw); rho = Zw / cc
    Vp_sq, Rho, A, Fx, Fz = G.coeficientes(G.une(cc), G.une(rho)); dz, hx, dt, nsteps, n_rec, nrec, ns_rec = c['dz'], c['hx'], c['dt'], c['nsteps'], c['n_rec'], c['nrec'], c['ns_rec']
    jb = janela_bloco(k, blk); sk = c['SK']
    dp = ctypes.POINTER(ctypes.c_double); ip = ctypes.POINTER(ctypes.c_int); fp = ctypes.POINTER(ctypes.c_float)
    pr = [G.une(v) for v in (c['sx'], c['sxh'], c['sz'], c['szh'])]; s32 = np.ascontiguousarray(c['sens'], dtype=np.int32)
    (bi0, bi1, bj0, bj1) = jb[0] if jb else (1, 3, 1, 3); bi0 -= 1; bi1 += 1; bj0 -= 1; bj1 += 1; bnz, bnx = bi1 - bi0, bj1 - bj0
    nq = nsteps // sk + 1; S = None if (so_J or not jb) else np.zeros((nq, bnz, bnx), dtype=np.float32)
    P = np.zeros((N, nrec)); W = np.zeros((N, nrec)); z0 = np.zeros(1)
    common = lambda mode, Qinj, GA, GFx, GFz, PP, WW, Sa: lib.fwi_run(ctypes.c_int(mode), *[m.ctypes.data_as(dp) for m in (Vp_sq, Rho, A, Fx, Fz)], ctypes.c_int(Nz), ctypes.c_int(Nx),
        *[m.ctypes.data_as(dp) for m in pr], ctypes.c_int(c['Lx']), ctypes.c_int(Nx - c['Lx']), ctypes.c_int(Nz - Lz), ctypes.c_int(Lz), ctypes.c_double(hx), ctypes.c_double(dz), ctypes.c_double(dt),
        ctypes.c_int(nsteps), ctypes.c_int(n_rec), ctypes.c_double(c['t0']), ctypes.c_double(c['s_src']), ctypes.c_int(c['Zsrc'] + Lz), ctypes.c_int(c['Zreg'] + Lz), s32.ctypes.data_as(ip), ctypes.c_int(N),
        PP.ctypes.data_as(dp), WW.ctypes.data_as(dp), ctypes.c_int(nrec), c['srcw'].ctypes.data_as(dp), (Sa.ctypes.data_as(fp) if Sa is not None else None), ctypes.c_int(sk),
        ctypes.c_int(bi0), ctypes.c_int(bi1), ctypes.c_int(bj0), ctypes.c_int(bj1), Qinj.ctypes.data_as(dp), GA.ctypes.data_as(dp), GFx.ctypes.data_as(dp), GFz.ctypes.data_as(dp))
    ga = np.zeros((bnz, bnx)); gfx = np.zeros((bnz, bnx)); gfz = np.zeros((bnz, bnx)); common(0, z0, ga, gfx, gfz, P, W, S)
    Hb = None
    if S is not None:                                                        # iluminacao: energia do campo direto guardado, somada no tempo (diagonal da pseudo-Hessiana)
        Hb = np.zeros((bnz, bnx))
        for i in range(0, nq, 64): Hb += np.sum(S[i:i + 64].astype(np.float64) ** 2, axis=0)
    Ps = Rop(P, ns_rec); Ws = Rop(W, ns_rec)
    rP = Bop(Ps - c['Pobs'][k], fmax); rW = Z_W * Bop(Ws - c['Wobs'][k], fmax); J = 0.5 * (np.sum(rP ** 2) + np.sum(rW ** 2))
    if so_J or not jb: return J, None, None
    gP = RTop(Bop(rP, fmax), nrec); gW = Z_W * RTop(Bop(rW, fmax), nrec)              # dJ/d(P_bruto), dJ/d(W_bruto) nas amostras brutas
    Q = np.zeros((N, 2, nsteps + 1)); i_r = np.arange(1, nrec) * n_rec; zr = c['Zreg'] + Lz
    for kk in range(N):
        rf = 0.5 * (Rho[zr, c['sens'][kk]] + Rho[zr + 1, c['sens'][kk]])
        Gn = np.zeros(nsteps + 1); Gn[i_r] = gW[kk, 1:nrec]; suf = np.cumsum(Gn[::-1])[::-1]; sgt = np.concatenate([suf[1:], [0.0]])     # sum_{m>n} Gn[m]
        sW = -(dt / (dz * rf)) * (sgt + 0.5 * Gn)
        pP = np.zeros(nsteps + 1); pP[i_r] = 0.5 * gP[kk, 1:nrec]
        Q[kk, 0] = pP - sW; Q[kk, 1] = pP + sW
    Q = np.ascontiguousarray(Q); ga[:] = 0; gfx[:] = 0; gfz[:] = 0; common(1, Q, ga, gfx, gfz, P, W, S)
    # cadeia: (dJ/dA, dJ/dFx, dJ/dFz) -> dJ/dm
    sl = inclinacao(Zw)[bi0:bi1, bj0:bj1]; Ab = A[bi0:bi1, bj0:bj1]; Fxb = Fx[bi0:bi1, bj0:bj1]; Fzb = Fz[bi0:bi1, bj0:bj1]
    grho = np.zeros((bnz, bnx)); tx = gfx * (-0.5 * Fxb ** 2); tz = gfz * (-0.5 * Fzb ** 2)
    grho += tx; grho[:, 1:] += tx[:, :-1]; grho += tz; grho[1:, :] += tz[:-1, :]
    rhob = rho[bi0:bi1, bj0:bj1]
    if Cfull is None: gm = ga * Ab * (1.0 + sl) + grho * rhob * (1.0 - sl)      # c = f(Z): d ln A/d ln Z = 1 + s, d ln rho/d ln Z = 1 - s  (Gardner: s = 1/(1+b))
    else: gm = np.stack([ga * Ab + grho * rhob, ga * Ab - grho * rhob])      # A = Z c, rho = Z / c  ->  d/d(ln Z) = A gA + rho grho ;  d/d(ln c) = A gA - rho grho
    (r0, r1, j0, j1) = jb[0]; g0 = jb[1]; out = np.zeros(((1,) if Cfull is None else (2,)) + (blk[1] - blk[0], blk[3] - blk[2]))
    sub = (gm[None] if Cfull is None else gm)[:, 1:-1, 1:-1]; out[:, :, (j0 + g0 - blk[2]):(j1 + g0 - blk[2])] = sub
    if Cfull is None: out = out[0]
    Hout = np.zeros((blk[1] - blk[0], blk[3] - blk[2])); Hout[:, (j0 + g0 - blk[2]):(j1 + g0 - blk[2])] = Hb[1:-1, 1:-1]
    return J, out, Hout


def J_grad(Zfull, blk, fmax, shots, pool, so_J=False, tile=None, Cfull=None):
    """J total e gradiente no bloco; o bloco e fatiado em colunas (tile) para limitar a memoria do campo guardado"""
    R0, R1, C0, C1 = blk; tile = tile or int(os.environ.get('TILE', 120)); tiles = [(c, min(c + tile, C1)) for c in range(C0, C1, tile)]
    if so_J:
        res = pool.map(um_tiro, [(k, Zfull, (R0, R1, C0, C1), fmax, True, Cfull) for k in shots]); return sum(r[0] for r in res), None
    g = np.zeros(((R1 - R0, C1 - C0) if Cfull is None else (2, R1 - R0, C1 - C0))); H = np.zeros((R1 - R0, C1 - C0)); J = 0.0
    for it_, (a, b) in enumerate(tiles):
        res = pool.map(um_tiro, [(k, Zfull, (R0, R1, a, b), fmax, False, Cfull) for k in shots])
        if it_ == 0: J = sum(r[0] for r in res)
        for r in res:
            if r[1] is not None: g[..., a - C0:b - C0] += r[1]; H[:, a - C0:b - C0] += r[2]
    return J, g, H


# ---------------------------------------------------------------- reparametrizacao (suavizacao multiescala + iluminacao)
# m = ln Z = m_inicio_da_banda + KAPPA * W * SM(delta) * (~agua);  otimiza-se delta.  SM = suavizacao gaussiana SIMETRICA (adjunto = ela mesma), W = pre-condicionador de iluminacao.
# gradiente exato: dJ/d delta = KAPPA * SM(W * dJ/dm)
def desloc(dl, W, sm, kappa, frozen): return kappa * W * sm(dl) * (~frozen)
def grad_dl(g, W, sm, kappa, frozen): return kappa * sm(W * g * (~frozen))
def fator_W(H, frozen, pp, eps, dz, hx):
    """W = (H_suave / H_p95)^(-pp/2), com piso eps*H_p95 (limita a amplificacao em zonas sem energia) e media 1 fora da agua"""
    Hs = gaussian_filter(H, (60.0 / dz, 300.0 / hx), mode='nearest'); ref = np.percentile(Hs[~frozen], 95); Hn = Hs + eps * ref; W = (Hn / ref) ** (-pp / 2.0); W[frozen] = 1.0
    return W / W[~frozen].mean()


# ---------------------------------------------------------------- modelo inicial e laco de otimizacao
def modelo_inicial(arq, c):
    """Z(x,z) na malha do simulador a partir de *_modelo.npz da inversao (Zd: profundidade x perfil), de uma FWI anterior, ou 'borrado:<sigma_m>' (teste: verdade borrada lateralmente)"""
    nz, nc = c['Vc'].shape
    if arq.startswith('borrado'):
        sig = float(arq.split(':')[1]) if ':' in arq else 500.0; Zt = c['Vc'] * c['Rc']
        return np.exp(gaussian_filter1d(np.log(Zt), sig / c['hx'], axis=1, mode='nearest'))
    d = np.load(arq)
    if 'blk' in d.files and 'Z' in d.files:                                 # continua de uma FWI anterior (*_modelo.npz da propria FWI)
        Z = d['Z'].astype(float)
        if Z.shape != (nz, nc):                                             # outra malha (ex.: FWI grossa -> fase fina): reamostra em z e em x
            zo = (np.arange(Z.shape[0]) + 0.5) * float(d['dz']); zn = (np.arange(nz) + 0.5) * c['dz']; xo = np.arange(Z.shape[1]) * float(d['hx']); xn = np.arange(nc) * c['hx']
            Z = np.array([np.interp(zn, zo, np.log(Z[:, j])) for j in range(Z.shape[1])]).T; Z = np.array([np.interp(xn, xo, Z[i]) for i in range(nz)]); return np.exp(Z)
        return Z
    Zd = d['Zd'].astype(float); dzi = float(d['dz']); xp = float(d['x0']) + np.arange(Zd.shape[1]) * float(d['dx_col'])
    for k in range(Zd.shape[1]):                                           # preenche NaN: agua no topo, ultimo valor valido embaixo
        v = Zd[:, k]; ok = np.isfinite(v)
        if ok.any(): idx = np.where(ok)[0]; v[:idx[0]] = AGUA_Z * 0.75; v[idx[-1] + 1:] = v[idx[-1]]
        else: v[:] = AGUA_Z * 0.75
    zi = (np.arange(Zd.shape[0]) + 0.5) * dzi; zf = (np.arange(nz) + 0.5) * c['dz']; xf = np.arange(nc) * c['hx']
    A1 = np.array([np.interp(zf, zi, Zd[:, k]) for k in range(Zd.shape[1])]).T          # (nz, ncol_perfis)
    return np.exp(np.array([np.interp(xf, xp, np.log(A1[i])) for i in range(nz)]))


def main():
    if len(sys.argv) < 4: sys.exit('fwi.py precisa de argumentos (normalmente quem chama e o fwi_tudo.py: rode ESSE).\nUso direto: python fwi.py marmousi_matrizes.mat 01_dados_....npz 02_lp_..._modelo.npz [prefixo_saida]')
    arq_mat, arq_obs, arq_ini = sys.argv[1:4]; pref = sys.argv[4] if len(sys.argv) > 4 else '03_fwi_' + os.path.splitext(os.path.basename(sys.argv[2]))[0].replace('01_dados_', '')
    compila(); obs = np.load(arq_obs); c = monta_ctx(arq_mat, obs)
    if os.environ.get('PARAM', 'z') == 'rel':      # PARAM=rel: c = f(Z) calibrada em "pocos" (POCOS_KM, ex. "4,8.5,13") no lugar de Gardner  (hipotese: calibracao com pocos)
        global REL; REL = carrega_relacao(c, [float(x) for x in os.environ.get('POCOS_KM', '4,8.5,13').split(',')]); Zv = c['Vc'] * c['Rc']; mv = Zv > AGUA_Z
        e_rel = 100 * np.mean(np.abs(gardner(Zv)[0][mv] / c['Vc'][mv] - 1)); REL, REL_s = None, REL; e_g = 100 * np.mean(np.abs(gardner(Zv)[0][mv] / c['Vc'][mv] - 1)); REL = REL_s
        print(f'relacao c=f(Z) calibrada em pocos x = {os.environ.get("POCOS_KM", "4,8.5,13")} km: erro de c vs verdadeiro (modelo todo) {e_rel:.2f}%  | Gardner: {e_g:.2f}%', flush=True)
    Z0 = modelo_inicial(arq_ini, c); Zt = c['Vc'] * c['Rc']
    bandas = [float(v) for v in os.environ.get('BANDAS', '8,12,16,20,25').split(',')]; nit = int(os.environ.get('ITER', 15)); passo = int(os.environ.get('TIROS', 1))
    shots = list(range(0, len(c['cols']), passo)); nz, nc = Z0.shape
    ag = np.median(Z0[:, nc // 2 - 5:nc // 2 + 5], axis=1) < AGUA_Z; r_mar = int(np.argmin(ag)) if ag.any() else 0     # primeira linha fora da agua
    R0 = int(float(os.environ['R0_M']) / c['dz']) if 'R0_M' in os.environ else r_mar; R1 = int(float(os.environ.get('R1_M', 3500)) / c['dz'])
    C0 = int(float(os.environ['X0_KM']) * 1000 / c['hx']) if 'X0_KM' in os.environ else int(c['cols'].min()); C1 = int(float(os.environ['X1_KM']) * 1000 / c['hx']) if 'X1_KM' in os.environ else int(c['cols'].max()) + c['cstep']
    blk = (R0, R1, C0, C1); print(f'malha dz={c["dz"]} hx={c["hx"]} | {len(shots)}/{len(c["cols"])} tiros, {c["N"]} sensores a {c["idx_sens"]*c["hx"]:g} m | bloco: z {R0*c["dz"]:.0f}-{R1*c["dz"]:.0f} m, x {C0*c["hx"]/1000:.2f}-{C1*c["hx"]/1000:.2f} km | sk={c["SK"]} | bandas {bandas} Hz', flush=True)
    dist = float(os.environ.get('DIST_KM', 0))      # DIST_KM>0: so usa tiros com centro a no maximo DIST_KM (km) do bloco (corta custo; 0 = todos os tiros cujas janelas tocam o bloco)
    if dist > 0:
        xb0, xb1 = C0 * c['hx'] / 1000, C1 * c['hx'] / 1000; shots = [k for k in shots if xb0 - dist <= c['cols'][k] * c['hx'] / 1000 <= xb1 + dist]; print(f'DIST_KM={dist:g}: {len(shots)} tiros a ate {dist:g} km do bloco', flush=True)
    from scipy.optimize import minimize
    Zc = Z0.copy(); sub = (slice(R0, R1), slice(C0, C1)); frozen = Zc[sub] < AGUA_Z; hist = []; nfz = frozen.size
    err = lambda Z: 100 * np.nanmean(np.abs(Z[sub] / Zt[sub] - 1)[~frozen])
    # PARAM=z (padrao): so Z, c por Gardner | PARAM=zc: Z e c INDEPENDENTES (rho = Z/c); c limitado a +-CTOL do inicial e com gradiente suavizado (C_SIGX, C_SIGZ em m; C_ESCALA)
    zc_on = os.environ.get('PARAM', 'z') == 'zc'; Cc = gardner(Z0)[0]; Vc = c['Vc']; CTOL = float(os.environ.get('CTOL', 0.12)); C_ESC = float(os.environ.get('C_ESCALA', 3.0))      # escala da variavel de c: ln c = ln c_ini + C_ESC * G(theta) (G = suavizacao gaussiana); C_ESC=3: iguala a sensibilidade de c e Z
    C_SIGX = float(os.environ.get('C_SIGX', 200)) / c['hx']; C_SIGZ = float(os.environ.get('C_SIGZ', 50)) / c['dz']
    if zc_on:
        d_ini = np.load(arq_ini) if os.path.exists(arq_ini) else None
        if d_ini is not None and 'C' in d_ini.files and d_ini['C'].shape == Cc.shape: Cc = d_ini['C'].astype(float); print('c inicial lido do modelo anterior (chave C)')
        C_ini = Cc.copy(); theta = np.zeros(frozen.shape)
        gsm = lambda a: gaussian_filter(a, (C_SIGZ, C_SIGX), mode='constant', cval=0.0)      # 'constant' => operador simetrico (adjunto = ele mesmo)
    # REPARAMETRIZACAO (PARAM=z/rel):  SUAV_M = sigma lateral (m) do gradiente por banda, ex. "200,80" (sigma vertical = SUAV_M * SUAV_ZFRAC); PRECOND_P > 0 liga o pre-condicionador de iluminacao (0,5 a 1);
    # PRECOND_EPS = piso (fracao do maximo); ESCALA_M = tamanho do 1o passo (padrao 0,01*sqrt(n variaveis): ~1% em Z por ponto)
    SUAV = [float(v) for v in os.environ.get('SUAV_M', '').split(',') if v.strip()]; ZFRAC = float(os.environ.get('SUAV_ZFRAC', 0.25)); PP = float(os.environ.get('PRECOND_P', 0)); PEPS = float(os.environ.get('PRECOND_EPS', 0.005)); PMODO = os.environ.get('PRECOND_MODO', 'g')      # PRECOND_MODO: g = equaliza a energia do gradiente (corrige o decaimento com a profundidade; recomendado) | h = energia do campo direto (quase uniforme em z neste caso)
    rep = (not zc_on) and (bool(SUAV) or PP > 0 or 'ESCALA_M' in os.environ); KAPPA = float(os.environ.get('ESCALA_M', 0.01 * np.sqrt((~frozen).sum()))) if rep else 1.0
    errc = lambda C: 100 * np.nanmean(np.abs(C[sub] / Vc[sub] - 1)[~frozen])
    print(f'erro medio vs modelo "verdadeiro" no bloco (so diagnostico): Z inicial {err(Zc):.2f}%' + (f' | c inicial {errc(Cc):.2f}%' if zc_on else '') + f' | parametrizacao: {"Z e c independentes" if zc_on else ("so Z (c = f(Z) calibrada em pocos)" if os.environ.get("PARAM") == "rel" else "so Z (c por Gardner)")}' + (f' | REPARAM: suavizacao {SUAV} m, iluminacao p={PP}, eps={PEPS}, escala {KAPPA:.2f}' if rep else ''), flush=True)
    T_FWI = time.time(); tb = len(bandas) * nit; print(f'previsao: ~{len(bandas)} bandas x ate {nit} iteracoes (~1,3 avaliacoes por iteracao); veja o tempo da 1a avaliacao e multiplique por ~{int(1.3*tb)}', flush=True)
    with get_context('fork').Pool(int(os.environ.get('NPROC', cpu_count()))) as pool:      # 'fork' explicito: o Python 3.14 usa 'forkserver' por padrao e os processos nao herdariam CTX
        for ib, fmax in enumerate(bandas):
            Jref = [None]; cont = [0]; t_banda = time.time(); m0 = np.log(Zc[sub]); st = dict(W=1.0)
            sx = (SUAV[min(ib, len(SUAV) - 1)] if SUAV else 0.0); sm = (lambda a, sx=sx: gaussian_filter(a, (sx * ZFRAC / c['dz'], sx / c['hx']), mode='constant', cval=0.0)) if sx > 0 else (lambda a: a)
            if rep: print(f'   [banda {fmax:g} Hz] sigma lateral do gradiente {sx:g} m (vertical {sx*ZFRAC:g} m)', flush=True)
            def fun(mv):
                t_av = time.time(); Z = Zc.copy()
                if rep: Z[sub] = np.exp(np.clip(m0 + desloc(mv.reshape(frozen.shape), st['W'], sm, KAPPA, frozen), np.log(Z_LIM[0]), np.log(Z_LIM[1])))
                else: Z[sub] = np.exp(mv[:nfz].reshape(frozen.shape))
                if zc_on:
                    th = mv[nfz:].reshape(frozen.shape); C = Cc.copy(); C[sub] = C_ini[sub] * np.exp(np.where(frozen, 0.0, C_ESC * gsm(th))); J, g, _ = J_grad(Z, blk, fmax, shots, pool, Cfull=C)
                    gc = C_ESC * gsm(g[1] * (~frozen)); gz = g[0] * (~frozen); gt = np.concatenate([gz.ravel(), gc.ravel()]); ex = f' | erro c {errc(C):.2f}%'
                else:
                    J, g, H = J_grad(Z, blk, fmax, shots, pool); ex = ''
                    if rep:
                        if PP > 0 and np.isscalar(st['W']): st['W'] = fator_W(H if PMODO == 'h' else g * g, frozen, PP, PEPS, c['dz'], c['hx'])      # fixa W na 1a avaliacao da banda (delta = 0 ali, o modelo nao depende de W)
                        gt = grad_dl(g, st['W'], sm, KAPPA, frozen).ravel()
                    else: gt = (g * (~frozen)).ravel()
                if Jref[0] is None: Jref[0] = J
                cont[0] += 1; print(f'   [{fmax:g} Hz] avaliacao {cont[0]:3d}: J/J0 = {J/Jref[0]:.4f} | erro Z vs verdadeiro {err(Z):.2f}%{ex} | esta avaliacao: {(time.time()-t_av)/60:.1f} min | total FWI: {(time.time()-T_FWI)/60:.1f} min | {time.strftime("%H:%M:%S")}', flush=True)
                return J / Jref[0], gt / Jref[0]
            m0f = m0.ravel(); lo = np.where(frozen.ravel(), m0f, np.log(Z_LIM[0])); hi = np.where(frozen.ravel(), m0f, np.log(Z_LIM[1]))
            if zc_on:
                loc = np.where(frozen.ravel(), 0.0, -CTOL / C_ESC); hic = np.where(frozen.ravel(), 0.0, CTOL / C_ESC)       # |ln c - ln c_ini| <= CTOL (a suavizacao nao aumenta o maximo)
                x0 = np.concatenate([m0f, theta.ravel()]); lo = np.concatenate([lo, loc]); hi = np.concatenate([hi, hic])
            elif rep: x0 = np.zeros(nfz); lo = np.where(frozen.ravel(), 0.0, -1.5 / KAPPA); hi = np.where(frozen.ravel(), 0.0, 1.5 / KAPPA)
            else: x0 = m0f
            r = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options=dict(maxiter=nit, maxcor=10, maxfun=int(1.6 * nit) + 5))
            if rep: Zc[sub] = np.exp(np.clip(m0 + desloc(r.x.reshape(frozen.shape), st['W'], sm, KAPPA, frozen), np.log(Z_LIM[0]), np.log(Z_LIM[1])))
            else: Zc[sub] = np.exp(r.x[:nfz].reshape(frozen.shape))
            if zc_on: theta = r.x[nfz:].reshape(frozen.shape).copy(); Cc[sub] = C_ini[sub] * np.exp(np.where(frozen, 0.0, C_ESC * gsm(theta)))
            hist.append((fmax, r.fun, err(Zc))); print(f'banda ate {fmax:g} Hz: J/J0 {r.fun:.4f}, {r.nit} iteracoes, erro Z vs verdadeiro {err(Zc):.2f}%' + (f', erro c {errc(Cc):.2f}%' if zc_on else '') + f' | banda levou {(time.time()-t_banda)/60:.1f} min', flush=True)
            extra = dict(C=Cc.astype(np.float32), Ctrue=Vc.astype(np.float32)) if zc_on else {}
            np.savez_compressed(pref + '_modelo.npz', Z=Zc.astype(np.float32), Z0=Z0.astype(np.float32), Ztrue=Zt.astype(np.float32), blk=np.array(blk), hx=c['hx'], dz=c['dz'], hist=np.array(hist), **extra)
    print(f'FWI concluida em {(time.time()-T_FWI)/60:.1f} min. Modelo em', pref + '_modelo.npz')


if __name__ == '__main__':
    main()