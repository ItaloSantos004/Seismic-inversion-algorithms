import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.ndimage import gaussian_filter

# Número de camadas usadas (mesmo ni da inversão) e passo do modelo
ni = 2800
dxm = 1.25

# Se True, plota o modelo suavizado (referência usada nos erros); se False, o modelo original
SUAVIZAR = False
sig = 3.0

print("Carregando dados do modelo")
dados = sio.loadmat('marmousi_matrizes.mat')
vm = np.array(dados['Vp'])[:ni, :]
rhom = np.array(dados['Rho'])[:ni, :]

if SUAVIZAR:
    vm = gaussian_filter(vm, sigma=sig)
    rhom = gaussian_filter(rhom, sigma=sig)
    sufixo = '_suavizado'
    prefixo = 'Smoothed '
else:
    sufixo = ''
    prefixo = ''

Zm = rhom * vm  # impedância = densidade * velocidade

nxm = vm.shape[1]
xkm1 = 0.0
xkm2 = (nxm - 1) * dxm / 1000
zkm = (ni * dxm) / 1000
eixo = [xkm1, xkm2, zkm, 0]

# Figuras para o artigo (PDF vetorial)
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'pdf.fonttype': 42,   # fontes embutidas (TrueType), editáveis na revista
})

def plota(img, titulo, rotulo_cb, cmap, nome_arquivo):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(img, aspect='auto', cmap=cmap, vmin=np.min(img), vmax=np.max(img), extent=eixo)
    ax.set_title(titulo, fontweight='bold')
    ax.set_xlabel('Horizontal distance (km)')
    ax.set_ylabel('Depth (km)')
    fig.colorbar(im, ax=ax, label=rotulo_cb, pad=0.02)
    fig.tight_layout()
    fig.savefig(nome_arquivo, format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

print("Gerando Imagem - Velocidade")
plota(vm, f'{prefixo}Marmousi Model - Velocity', 'Velocity (m/s)', 'jet',
      f'artigo_modelo_marmousi_velocidade{sufixo}.pdf')

print("Gerando Imagem - Densidade")
plota(rhom, f'{prefixo}Marmousi Model - Density', r'Density (kg/m$^3$)', 'viridis',
      f'artigo_modelo_marmousi_densidade{sufixo}.pdf')

print("Gerando Imagem - Impedância")
plota(Zm, f'{prefixo}Marmousi Model - Impedance', r'Impedance (kg m$^{-2}$ s$^{-1}$)', 'magma',
      f'artigo_modelo_marmousi_impedancia{sufixo}.pdf')

print("Pronto!")