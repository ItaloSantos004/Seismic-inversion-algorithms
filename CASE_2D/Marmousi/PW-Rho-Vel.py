import numpy as np
import scipy.io as sio
from numba import njit, prange
from scipy.ndimage import gaussian_filter

#carregando os dados originais
print("Carregando dados do Marmousi")
dados = sio.loadmat('marmousi_matrizes.mat')
Vel = np.ascontiguousarray(dados['Vp'])
Rho = np.ascontiguousarray(dados['Rho'])

#suavizando modelo
print("Suavizando Modelo")
sig = 3.0
Vel_suav = gaussian_filter(Vel, sigma=sig)
Rho_suav = gaussian_filter(Rho, sigma=sig)

#parametros
dx = 50.0              
w0 = 2 * np.pi * 50  
n_sens = 31 #numero de sensores na janela          
ni = 2800      
nt = 5600                

#amostrando os dados da matriz suavizada
idx = int(dx // 1.25)
Vel_idx = Vel_suav[:ni, ::idx]
Rho_idx = Rho_suav[:ni, ::idx] 
Nz_idx, Nx_idx = Vel_idx.shape

print(f"Amostragem dos dados para {Nx_idx} colunas e {Nz_idx} camadas.")

#Matrizes no domínio dos ângulos
P_ang = np.zeros((Nx_idx, n_sens, nt))
W_ang = np.zeros((Nx_idx, n_sens, nt))

#Matrizes finais
P_real = np.zeros((Nx_idx, n_sens, nt))
W_real = np.zeros((Nx_idx, n_sens, nt))

#Vetor do numero de onda
xi = (2 * np.pi / (n_sens * dx)) * np.arange(-(n_sens//2), (n_sens//2) + 1)
fonte = np.zeros(nt)
fonte[2] = 1.0 #fonte

print("Modelagem Direta")

@njit(parallel=True, fastmath=True)
def geradorPW(Vel_idx, Rho_idx, Paux, Waux, xi, fonte, w0, ni, nt, Nx_idx, n_sens):
    for col in prange(Nx_idx):

        if col % 10 == 0:
            print("Processando coluna:", col, "/", Nx_idx)

        creal = Vel_idx[:, col]
        preal = Rho_idx[:, col] 
        
        Pteo = np.zeros((n_sens, nt))
        Wteo = np.zeros((n_sens, nt))

        #o passo j so usa o passo j-1: guarda apenas dois vetores de tamanho ni em vez da grade (ni, nt)
        P_ant = np.zeros(ni)
        W_ant = np.zeros(ni)
        P_nov = np.zeros(ni)
        W_nov = np.zeros(ni)
        
        for m in range(n_sens):
            Zm = np.zeros(ni)
            for i in range(ni):
                termo = (w0 / creal[i])**2 - xi[m]**2
                if termo > 0:
                    kz = np.sqrt(termo)
                    Zm[i] = preal[i] * w0 / kz
                else:
                    Zm[i] = Zm[i-1] if i > 0 else (preal[i] * creal[i])
            
            P_ant[:] = 0.0
            W_ant[:] = 0.0
            
            for j in range(1, nt):
                P_nov[:] = 0.0
                W_nov[:] = 0.0

                if (0 + j) % 2 == 0:
                    P_nov[0] = fonte[j]
                    U = Zm[0] * W_ant[1] - P_ant[1]
                    W_nov[0] = (P_nov[0] + U) / Zm[0]
                
                for i in range(1, ni - 1):
                    if (i + j) % 2 == 0:
                        D = Zm[i-1] * W_ant[i-1] + P_ant[i-1]
                        U = Zm[i] * W_ant[i+1] - P_ant[i+1]
                        W_nov[i] = (D + U) / (Zm[i-1] + Zm[i])
                        P_nov[i] = (Zm[i] * D - Zm[i-1] * U) / (Zm[i-1] + Zm[i])
                
                if (ni - 1 + j) % 2 == 0:
                    D = Zm[ni-2] * W_ant[ni-2] + P_ant[ni-2]
                    W_nov[ni-1] = D / (2 * Zm[ni-2])
                    P_nov[ni-1] = D / 2.0

                #so a superficie e guardada no tempo; o passo atual vira o anterior
                Pteo[m, j] = P_nov[0]
                Wteo[m, j] = W_nov[0]
                P_ant[:] = P_nov
                W_ant[:] = W_nov
            
        for j in range(nt):
            Paux[col, :, j] = Pteo[:, j]
            Waux[col, :, j] = Wteo[:, j]

print("Gerando os dados PW")
geradorPW(Vel_idx, Rho_idx, P_ang, W_ang, xi, fonte, w0, ni, nt, Nx_idx, n_sens)

print("Aplicando transformada de Fourier")
for col in range(Nx_idx):
    for j in range(nt):
        P_real[col, :, j] = np.real(np.fft.ifft(np.fft.ifftshift(P_ang[col, :, j])))
        W_real[col, :, j] = np.real(np.fft.ifft(np.fft.ifftshift(W_ang[col, :, j])))

#salvando tudo
np.savez('dados_marmousi_P_W_padrao.npz', P_real=P_real, W_real=W_real, Vp_real=Vel_idx, Rho_real=Rho_idx)

print("Dados salvos")