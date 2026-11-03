import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool, cpu_count
import scipy.io as sio

#fracao da regiao propagante usada (margem para longe do angulo critico, onde kz -> 0)
FRAC_PROP = 0.95

#limites dos parametros: (rho_min, rho_max), (c_min, c_max)
lim = [(900, 3000), (1000, 5100)]

#inverte cada coluna
def inversao(args):
    #extraindo os dados necessarios
    id, Pc, Wc, xi, w0, ni, nt2, n_sens = args
    
    print(f"Calculando coluna {id+1}") 
    
    rho_min, rho_max = lim[0]
    c_min, c_max = lim[1]
    Z_min = rho_min * c_min
    #nos canais mantidos, Z = rho*c/sqrt(1-(xi*c/w0)^2) <= rho_max*c_max/sqrt(1-FRAC_PROP^2)
    Z_max = rho_max * c_max / np.sqrt(1 - FRAC_PROP**2)

    #canais propagantes para qualquer c admissivel (ondas evanescentes ficam de fora)
    prop = xi**2 < (FRAC_PROP * w0 / c_max)**2
    canais = np.where(prop)[0]
    xi2 = xi[prop]**2
    
    vel_id = np.zeros(ni)
    rho_id = np.zeros(ni)
    Zrec = np.zeros((len(canais), ni))
    
    for k, m in enumerate(canais):
        Pinv = np.zeros(nt2)
        Winv = np.zeros(nt2)
        Zinv = np.zeros(ni)
        
        #superficie (guarda so a camada atual: a recursao so usa a camada anterior)
        j = np.arange(0, nt2 - 2, 2)
        Pinv[j] = Pc[m, j + 2]
        Winv[j] = Wc[m, j + 2]
                
        if Winv[0] != 0 and np.isfinite(Winv[0]):
            Zinv[0] = Pinv[0] / Winv[0]
        else:
            Zinv[0] = Z_min
            
        Zinv[0] = np.clip(Zinv[0], Z_min, Z_max)
            
        #recursao layer-peeling
        for i in range(1, ni):
            Zi = Zinv[i - 1]

            j = np.arange(i, nt2 - i, 2)
            a = Winv[j-1] + Winv[j+1]
            b = Winv[j-1] - Winv[j+1]
            c = Pinv[j-1] + Pinv[j+1]
            d = Pinv[j-1] - Pinv[j+1]

            Winv_nov = np.zeros(nt2)
            Pinv_nov = np.zeros(nt2)
            Winv_nov[j] = 0.5 * (a + d / Zi)
            Pinv_nov[j] = 0.5 * (Zi * b + c)
            Winv, Pinv = Winv_nov, Pinv_nov
                    
            if Winv[i] != 0 and np.isfinite(Winv[i]):
                Znovo = Pinv[i] / Winv[i]
                Zinv[i] = np.clip(Znovo, Z_min, Z_max) if np.isfinite(Znovo) else Zinv[i-1]
            else:
                Zinv[i] = Zinv[i-1]
                
        Zrec[k] = Zinv
            
    #Otimizador de minimos quadrados (TRF) para separar velocidade e densidade
    chute_rho = 1000.0 #chute inicial
    chute_c = 1500.0

    for i in range(ni):
        Z_medido = Zrec[:, i]
        
        #normaliza o residuo para estabilidade numerica
        escala_Z = np.median(Z_medido)

        def residuos(p):
            rho, c = p
            kz = np.sqrt((w0 / c)**2 - xi2)
            return (Z_medido - rho * w0 / kz) / escala_Z
        
        try:
            res = least_squares(
                residuos,
                x0=[chute_rho, chute_c],
                method='trf',
                bounds=([rho_min, c_min], [rho_max, c_max]),
                max_nfev=300
            )
            chute_rho, chute_c = res.x
        except Exception:
            pass #mantem a solucao da camada anterior

        vel_id[i] = chute_c
        rho_id[i] = chute_rho

    return id, vel_id, rho_id 

if __name__ == '__main__':
    #extraindo os dados para inversão
    dados = np.load('dados_marmousi_P_W_padrao.npz')
    P_real = dados['P_real']
    W_real = dados['W_real']
    Vel_idx = dados['Vp_real']
    Rho_idx = dados['Rho_real']

    #parametros
    Nx_idx, n_sens, nt = P_real.shape
    ni = 2800                  
    nt2 = nt 
    dx = 50.0
    w0 = 2 * np.pi * 50
    xi = (2 * np.pi / (n_sens * dx)) * np.arange(-(n_sens//2), (n_sens//2) + 1)

    n_prop = int(np.sum(xi**2 < (FRAC_PROP * w0 / lim[1][1])**2))
    print(f"Canais propagantes (sem evanescentes): {n_prop} de {n_sens}")
    assert n_prop >= 2, "canais propagantes insuficientes para separar rho e c"

    print("Inicio - fazendo transformada de fourier")

    #fazendo trasnformada para voltar pro dominio dos angulos
    P_canal = np.zeros_like(P_real)
    W_canal = np.zeros_like(W_real)

    for id in range(Nx_idx):
        for j in range(nt):
            P_canal[id, :, j] = np.real(np.fft.fftshift(np.fft.fft(P_real[id, :, j])))
            W_canal[id, :, j] = np.real(np.fft.fftshift(np.fft.fft(W_real[id, :, j])))

    print("Iniciando Inversão das colunas")
    
    #organizando os argumentos para a função
    arg = []
    for id in range(Nx_idx):
        arg.append((id, P_canal[id, :, :], W_canal[id, :, :], xi, w0, ni, nt2, n_sens))
     
    num_nucleos = cpu_count()
    print(f"Usando {num_nucleos} núcleos")
    
    Vel_rec = np.zeros((ni, Nx_idx))
    Rho_rec = np.zeros((ni, Nx_idx))
    
    with Pool(processes=num_nucleos) as pool: #roda em paralelo
        resultados = pool.map(inversao, arg)
        
    #organiza de volta 
    for id, vel_id, rho_id in resultados:
        Vel_rec[:, id] = vel_id
        Rho_rec[:, id] = rho_id
        
    print("Inversão Concluída")

    #Salvando as matrizes de inversão para comparação futura
    np.savez('matrizes_inversao_padrao.npz', Vel_rec=Vel_rec, Rho_rec=Rho_rec)
    print("Matrizes Salvas")

    print("Carregando dados originais")
    dados_marmousi = sio.loadmat('marmousi_matrizes.mat')
    vm = np.array(dados_marmousi['Vp'])[:ni, :]
    rhom = np.array(dados_marmousi['Rho'])[:ni, :]

    print("Suavizando")
    sig = 3.0
    vm_suav = gaussian_filter(vm, sigma=sig)
    rhom_suav = gaussian_filter(rhom, sigma=sig)

    dxm = 1.25
    nxm = vm.shape[1]

    print("Interpolando matrizes invertidas")
    xinv  = np.arange(Nx_idx) * dx 
    xm = np.arange(nxm) * dxm

    vint = np.zeros((ni, nxm)) 
    rhoint = np.zeros((ni, nxm))

    for i in range(ni):
        int_v = interp1d(xinv, Vel_rec[i, :], kind='cubic', fill_value='extrapolate')
        vint[i, :] = int_v(xm)
        
        int_rho = interp1d(xinv, Rho_rec[i, :], kind='cubic', fill_value='extrapolate')
        rhoint[i, :] = int_rho(xm)

    #impedancia (referencia suavizada e reconstruida)
    Zm_suav = rhom_suav * vm_suav
    Zint = rhoint * vint

    xkm1 = xm[0] / 1000
    xkm2 = xm[-1] / 1000
    zkm = (ni * dxm) / 1000
    eixo = [xkm1, xkm2, zkm, 0] 

    # Figuras para o artigo (PDF vetorial, apenas a imagem reconstruída)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'pdf.fonttype': 42,   # fontes embutidas (TrueType), editáveis na revista
    })

    def plota(img, titulo, rotulo_cb, cmap, vmin, vmax, nome_arquivo):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        im = ax.imshow(img, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=eixo)
        ax.set_title(titulo, fontweight='bold')
        ax.set_xlabel('Horizontal distance (km)')
        ax.set_ylabel('Depth (km)')
        fig.colorbar(im, ax=ax, label=rotulo_cb, pad=0.02)
        fig.tight_layout()
        fig.savefig(nome_arquivo, format='pdf', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # Escala de cores fixada pelo modelo de referência (suavizado), igual aos códigos com ruído
    print("Gerando Imagem - Velocidade")
    plota(vint, 'Reconstructed Velocity (Noise-free)', 'Velocity (m/s)', 'jet',
          np.min(vm_suav), np.max(vm_suav), 'artigo_marmousi_velocidade_sem_ruido.pdf')

    print("Gerando Imagem - Densidade")
    plota(rhoint, 'Reconstructed Density (Noise-free)', r'Density (kg/m$^3$)', 'viridis',
          np.min(rhom_suav), np.max(rhom_suav), 'artigo_marmousi_densidade_sem_ruido.pdf')

    print("Gerando Imagem - Impedância")
    plota(Zint, 'Reconstructed Impedance (Noise-free)', r'Impedance (kg m$^{-2}$ s$^{-1}$)', 'magma',
          np.min(Zm_suav), np.max(Zm_suav), 'artigo_marmousi_impedancia_sem_ruido.pdf')

    print("Pronto!")