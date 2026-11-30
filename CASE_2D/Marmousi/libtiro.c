#include <math.h>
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
