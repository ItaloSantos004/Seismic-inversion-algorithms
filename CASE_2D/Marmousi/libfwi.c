#include <math.h>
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
