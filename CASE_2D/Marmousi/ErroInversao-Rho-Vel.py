import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
import scipy.io as sio

#limite superior da escala de cores do erro (%), igual aos codigos com ruido
ERRO_MAX = 100

print("Carregando matrizes de inversão (Velocidade e Densidade)...")
dados_inv = np.load('matrizes_inversao_padrao.npz')
vinv = dados_inv['Vel_rec']
rhoinv = dados_inv['Rho_rec']

#parametros
ni, Nx_idx = vinv.shape
dx = 50.0

print("Carregando dados originais")
dados = sio.loadmat('marmousi_matrizes.mat')
vm = np.array(dados['Vp'])[:ni, :]
rhom = np.array(dados['Rho'])[:ni, :]

#suavizando o modelo
print("Suavizando dados originais")
sig = 3.0
vm_suav = gaussian_filter(vm, sigma=sig)
rhom_suav = gaussian_filter(rhom, sigma=sig)

dxm = 1.25
nxm = vm.shape[1]

print("Interpolação")

xinv  = np.arange(Nx_idx) * dx #posiçoes
xm = np.arange(nxm) * dxm

#matrizes interpoladas
vint = np.zeros((ni, nxm)) 
rhoint = np.zeros((ni, nxm))

#interpola cada linha
for i in range(ni):
    #velocidade
    int_v = interp1d(xinv, vinv[i, :], kind='cubic', fill_value='extrapolate')
    vint[i, :] = int_v(xm)
    
    #densidade
    int_rho = interp1d(xinv, rhoinv[i, :], kind='cubic', fill_value='extrapolate')
    rhoint[i, :] = int_rho(xm)

print("Matrizes de erro")
#erro velocidade
abs_erro_v = np.abs(vint - vm_suav)
rel_erro_v = (abs_erro_v / vm_suav) * 100

#erro densidade
abs_erro_rho = np.abs(rhoint - rhom_suav)
rel_erro_rho = (abs_erro_rho / rhom_suav) * 100

#erro impedancia (referencia suavizada e reconstruida)
Zm_suav = rhom_suav * vm_suav
Zint = rhoint * vint
abs_erro_Z = np.abs(Zint - Zm_suav)
rel_erro_Z = (abs_erro_Z / Zm_suav) * 100

#maximos sem a ultima camada, que nao e recuperavel
print(f"Erro máximo de Velocidade: {np.max(rel_erro_v[:-1]):.2f}%")
print(f"Erro máximo de Densidade: {np.max(rel_erro_rho[:-1]):.2f}%")
print(f"Erro máximo de Impedância: {np.max(rel_erro_Z[:-1]):.2f}%")

#eixos em km
xkm1 = xm[0] / 1000
xkm2 = xm[-1] / 1000
zkm = (ni * dxm) / 1000
eixo = [xkm1, xkm2, zkm, 0] 

# Figuras para o artigo (PDF vetorial, apenas a matriz de erro)
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'pdf.fonttype': 42,   # fontes embutidas (TrueType), editáveis na revista
})

def plota_erro(erro, titulo, nome_arquivo):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(erro, aspect='auto', cmap='turbo', vmin=0, vmax=ERRO_MAX, extent=eixo)
    ax.set_title(titulo, fontweight='bold')
    ax.set_xlabel('Horizontal distance (km)')
    ax.set_ylabel('Depth (km)')
    fig.colorbar(im, ax=ax, label='Relative error (%)', pad=0.02)
    fig.tight_layout()
    fig.savefig(nome_arquivo, format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

print("Imagem - Velocidade")
plota_erro(rel_erro_v, 'Velocity Relative Error (Noise-free)', 'artigo_erro_marmousi_velocidade_sem_ruido.pdf')

print("Imagem - Densidade")
plota_erro(rel_erro_rho, 'Density Relative Error (Noise-free)', 'artigo_erro_marmousi_densidade_sem_ruido.pdf')

print("Imagem - Impedância")
plota_erro(rel_erro_Z, 'Impedance Relative Error (Noise-free)', 'artigo_erro_marmousi_impedancia_sem_ruido.pdf')

print("Pronto")