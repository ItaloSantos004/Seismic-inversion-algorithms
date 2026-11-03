import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool, cpu_count
import scipy.io as sio

# Fração da região propagante usada (margem para longe do ângulo crítico, onde kz -> 0)
FRAC_PROP = 0.95

# Limites dos parâmetros: (rho_min, rho_max), (c_min, c_max)
lim = [(900, 3000), (1000, 5100)]

# Função para cada coluna
def inversao(args):
    id, Pc, Wc, xi, w0, ni, nt2, n_sens = args

    print(f"Calculando coluna {id+1}")
    
    rho_min, rho_max = lim[0]
    c_min, c_max = lim[1]
    
    Z_min = rho_min * c_min                         # limite inferior de Z (layer peeling e Z0)
    Z0_max = rho_max * c_max                        # limite superior de Z0 = rho*c
    # Nos canais mantidos, Z = rho*c/sqrt(1-(xi*c/w0)^2) <= rho_max*c_max/sqrt(1-FRAC_PROP^2)
    Z_max = Z0_max / np.sqrt(1 - FRAC_PROP**2)      # teto do Z por canal no layer peeling

    # Canais propagantes para qualquer c admissível (ondas evanescentes ficam de fora)
    prop = xi**2 < (FRAC_PROP * w0 / c_max)**2
    canais = np.where(prop)[0]
    xi2 = xi[prop]**2
    
    vel_id = np.zeros(ni)
    rho_id = np.zeros(ni)
    Z0_id = np.zeros(ni) # Vetor para armazenar Z0 direto
    Zrec = np.zeros((len(canais), ni))
    
    for k, m in enumerate(canais):
        Pinv = np.zeros(nt2)
        Winv = np.zeros(nt2)
        Zinv = np.zeros(ni)
        
        # Superfície (guarda só a camada atual: a recursão só usa a camada anterior)
        j = np.arange(0, nt2 - 2, 2)
        Pinv[j] = Pc[m, j + 2]
        Winv[j] = Wc[m, j + 2]
                
        if Winv[0] != 0 and np.isfinite(Winv[0]):
            Zinv[0] = Pinv[0] / Winv[0]
        else:
            Zinv[0] = Z_min
            
        Zinv[0] = np.clip(Zinv[0], Z_min, Z_max)
            
        # Recursão Layer-Peeling
        for i in range(1, ni):
            Zi = Zinv[i - 1]

            j = np.arange(i, nt2 - i, 2)
            a = Winv[j-1] + Winv[j+1]
            b = Winv[j-1] - Winv[j+1]
            c_calc = Pinv[j-1] + Pinv[j+1]
            d = Pinv[j-1] - Pinv[j+1]

            Winv_nov = np.zeros(nt2)
            Pinv_nov = np.zeros(nt2)
            Winv_nov[j] = 0.5 * (a + d / Zi)
            Pinv_nov[j] = 0.5 * (Zi * b + c_calc)
            Winv, Pinv = Winv_nov, Pinv_nov
                    
            if Winv[i] != 0 and np.isfinite(Winv[i]):
                Znovo = Pinv[i] / Winv[i]
                Zinv[i] = np.clip(Znovo, Z_min, Z_max) if np.isfinite(Znovo) else Zinv[i-1]
            else:
                Zinv[i] = Zinv[i-1]
                
        Zrec[k] = Zinv
            
    # Otimizador Mínimos Quadrados Reparametrizado (Z0, c)
    chute_rho = (rho_min + rho_max) / 2.0 
    chute_c = (c_min + c_max) / 2.0

    for i in range(ni):
        Z_medido = Zrec[:, i]
        
        # Normalização da escala para estabilidade numérica com ruído
        escala_Z = np.median(Z_medido)

        def residuos_reparam(p):
            Z0, c_opt = p
            kz = np.sqrt((w0 / c_opt)**2 - xi2)
            return (Z_medido - (Z0 / c_opt) * w0 / kz) / escala_Z
        
        try:
            res = least_squares(
                residuos_reparam,
                x0=[chute_rho * chute_c, chute_c],
                method='trf',
                bounds=([Z_min, c_min], [Z0_max, c_max]),
                max_nfev=300
            )
            
            # Desempacotando a resposta do otimizador
            Z0_rec, crec = res.x
            
            # Recuperando a densidade a partir da impedância (a caixa em Z0 não limita rho)
            prec = np.clip(Z0_rec / crec, rho_min, rho_max)

        except Exception:
            # mantém a solução da camada anterior
            prec = chute_rho
            crec = chute_c
            Z0_rec = prec * crec

        chute_rho = prec
        chute_c = crec
        
        vel_id[i] = crec
        rho_id[i] = prec 
        Z0_id[i] = Z0_rec

    return id, vel_id, rho_id, Z0_id # Agora retorna a impedância diretamente


if __name__ == '__main__':
    # Carregando os dados sinteticos
    print("Carregando dados PW")
    dados = np.load('dados_marmousi_P_W_padrao.npz')
    P_real = dados['P_real']
    W_real = dados['W_real']
    
    Nx_idx, n_sens, nt = P_real.shape
    ni = 2800                  
    nt2 = nt 
    dx = 50.0
    w0 = 2 * np.pi * 50
    xi = (2 * np.pi / (n_sens * dx)) * np.arange(-(n_sens//2), (n_sens//2) + 1)

    n_prop = int(np.sum(xi**2 < (FRAC_PROP * w0 / lim[1][1])**2))
    print(f"Canais propagantes (sem evanescentes): {n_prop} de {n_sens}")
    assert n_prop >= 2, "canais propagantes insuficientes para separar rho e c"

    # Injetando ruído
    SNR_dB = 20
    N_tiros = 10
    fator_ruido = 10.0 ** (-SNR_dB / 20.0)

    Vel_acumulada = np.zeros((ni, Nx_idx))
    Rho_acumulada = np.zeros((ni, Nx_idx))
    Z0_acumulada = np.zeros((ni, Nx_idx)) # NOVO: Acumulador de Z0

    num_nucleos = cpu_count()
    print(f"Usando {num_nucleos} núcleos. Iniciando loop de tiros com SNR = {SNR_dB} dB")
    
    with Pool(processes=num_nucleos) as pool:
        for tiro in range(1, N_tiros + 1):
            print(f"Loop: {tiro}/{N_tiros}")
            
            P_noisy = np.zeros_like(P_real)
            W_noisy = np.zeros_like(W_real)
            
            # Injeção de ruído em cada coluna
            for col in range(Nx_idx):
                rms_P = np.sqrt(np.mean(P_real[col]**2))
                rms_W = np.sqrt(np.mean(W_real[col]**2))
                
                ruido_P = np.random.randn(*P_real[col].shape)
                ruido_W = np.random.randn(*W_real[col].shape)
                
                P_noisy[col] = P_real[col] + (fator_ruido * rms_P) * ruido_P
                W_noisy[col] = W_real[col] + (fator_ruido * rms_W) * ruido_W

            # Transformada de Fourier
            P_canal = np.zeros_like(P_noisy)
            W_canal = np.zeros_like(W_noisy)
            
            for id in range(Nx_idx):
                for j in range(nt):
                    P_canal[id, :, j] = np.real(np.fft.fftshift(np.fft.fft(P_noisy[id, :, j])))
                    W_canal[id, :, j] = np.real(np.fft.fftshift(np.fft.fft(W_noisy[id, :, j])))
                    
            arg = []
            for id in range(Nx_idx):
                arg.append((id, P_canal[id, :, :], W_canal[id, :, :], xi, w0, ni, nt2, n_sens))
            
            resultados = pool.map(inversao, arg)
            
            # Desempacotando e acumulando a Impedância também
            for id, vel_id, rho_id, Z0_id in resultados:
                Vel_acumulada[:, id] += vel_id
                Rho_acumulada[:, id] += rho_id
                Z0_acumulada[:, id] += Z0_id

    print("Tirando a média")
    Vel_rec = Vel_acumulada / N_tiros
    Rho_rec = Rho_acumulada / N_tiros
    Z0_rec_media = Z0_acumulada / N_tiros # NOVO: Média da impedância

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
    Zint = np.zeros((ni, nxm)) # NOVO: Matriz para Z interpolada

    for i in range(ni):
        int_v = interp1d(xinv, Vel_rec[i, :], kind='cubic', fill_value='extrapolate')
        vint[i, :] = int_v(xm)
        
        int_rho = interp1d(xinv, Rho_rec[i, :], kind='cubic', fill_value='extrapolate')
        rhoint[i, :] = int_rho(xm)
        
        # NOVO: Interpolando a Impedância diretamente, sem multiplicar v*rho
        int_Z = interp1d(xinv, Z0_rec_media[i, :], kind='cubic', fill_value='extrapolate')
        Zint[i, :] = int_Z(xm)

    print("Calculando matrizes de erro")
    # Cálculo das Impedâncias reais (suavizadas)
    Zm_suav = rhom_suav * vm_suav

    abs_erro_v = np.abs(vint - vm_suav)
    rel_erro_v = (abs_erro_v / np.maximum(vm_suav, 1e-10)) * 100

    abs_erro_rho = np.abs(rhoint - rhom_suav)
    rel_erro_rho = (abs_erro_rho / np.maximum(rhom_suav, 1e-10)) * 100

    abs_erro_Z = np.abs(Zint - Zm_suav)
    rel_erro_Z = (abs_erro_Z / np.maximum(Zm_suav, 1e-10)) * 100

    # Cálculo do Erro Médio, Mediana e Máximo (sem a última camada, que não é recuperável)
    mean_erro_v, median_erro_v, max_erro_v = np.mean(rel_erro_v[:-1]), np.median(rel_erro_v[:-1]), np.max(rel_erro_v[:-1])
    mean_erro_rho, median_erro_rho, max_erro_rho = np.mean(rel_erro_rho[:-1]), np.median(rel_erro_rho[:-1]), np.max(rel_erro_rho[:-1])
    mean_erro_Z, median_erro_Z, max_erro_Z = np.mean(rel_erro_Z[:-1]), np.median(rel_erro_Z[:-1]), np.max(rel_erro_Z[:-1])

    print("-" * 65)
    print(f"VELOCIDADE -> Médio: {mean_erro_v:.2f}% | Mediana: {median_erro_v:.2f}% | Máximo: {max_erro_v:.2f}%")
    print(f"DENSIDADE  -> Médio: {mean_erro_rho:.2f}% | Mediana: {median_erro_rho:.2f}% | Máximo: {max_erro_rho:.2f}%")
    print(f"IMPEDÂNCIA -> Médio: {mean_erro_Z:.2f}% | Mediana: {median_erro_Z:.2f}% | Máximo: {max_erro_Z:.2f}%")
    print("-" * 65)
    
    # Salvando estatísticas em um arquivo txt
    nome_arquivo_txt = f'estatisticas_erro2_{N_tiros}_SNR{SNR_dB}.txt'
    with open(nome_arquivo_txt, 'w', encoding='utf-8') as f:
        f.write(f"Resultados da Inversão Sísmica - {N_tiros} tiro(s) | SNR: {SNR_dB} dB\n")
        f.write("-" * 65 + "\n")
        f.write(f"VELOCIDADE -> Erro Médio: {mean_erro_v:.2f}% | Mediana: {median_erro_v:.2f}% | Máximo: {max_erro_v:.2f}%\n")
        f.write(f"DENSIDADE  -> Erro Médio: {mean_erro_rho:.2f}% | Mediana: {median_erro_rho:.2f}% | Máximo: {max_erro_rho:.2f}%\n")
        f.write(f"IMPEDÂNCIA -> Erro Médio: {mean_erro_Z:.2f}%   | Mediana: {median_erro_Z:.2f}% | Máximo: {max_erro_Z:.2f}%\n")
    print(f"Estatísticas de erro salvas no arquivo: {nome_arquivo_txt}")

    xkm1 = xm[0] / 1000
    xkm2 = xm[-1] / 1000
    zkm = (ni * dxm) / 1000
    eixo = [xkm1, xkm2, zkm, 0] 

    # Visualização - Velocidade
    print("Gerando Imagem - Velocidade")
    fig_v, axes_v = plt.subplots(3, 1, figsize=(14, 12))
    min_vel, max_vel = np.min(vm_suav), np.max(vm_suav)

    im1 = axes_v[0].imshow(vm_suav, aspect='auto', cmap='jet', vmin=min_vel, vmax=max_vel, extent=eixo)
    axes_v[0].set_title('Marmousi Suavizado - Velocidade', fontweight='bold')
    axes_v[0].set_ylabel('Profundidade (km)')
    fig_v.colorbar(im1, ax=axes_v[0], label='Velocidade (m/s)')

    im2 = axes_v[1].imshow(vint, aspect='auto', cmap='jet', vmin=min_vel, vmax=max_vel, extent=eixo)
    axes_v[1].set_title(f'Inversão com Interpolação - Velocidade (SNR {SNR_dB}dB)', fontweight='bold')
    axes_v[1].set_ylabel('Profundidade (km)')
    fig_v.colorbar(im2, ax=axes_v[1], label='Velocidade (m/s)')

    im3 = axes_v[2].imshow(rel_erro_v, aspect='auto', cmap='turbo', vmin=0, vmax=100, extent=eixo)
    axes_v[2].set_title('Erro (%)', fontweight='bold')
    axes_v[2].set_xlabel('X (km)')
    axes_v[2].set_ylabel('Profundidade (km)')
    fig_v.colorbar(im3, ax=axes_v[2], label='Erro (%)')

    fig_v.tight_layout()
    fig_v.savefig(f'erro2_marmousi_velocidade_{N_tiros}_SNR{SNR_dB}.png', dpi=300)
    plt.close(fig_v)

    # Visualização - Densidade
    print("Gerando Imagem - Densidade")
    fig_r, axes_r = plt.subplots(3, 1, figsize=(14, 12))
    min_rho, max_rho = np.min(rhom_suav), np.max(rhom_suav)

    im4 = axes_r[0].imshow(rhom_suav, aspect='auto', cmap='viridis', vmin=min_rho, vmax=max_rho, extent=eixo)
    axes_r[0].set_title('Marmousi Suavizado - Densidade', fontweight='bold')
    axes_r[0].set_ylabel('Profundidade (km)')
    fig_r.colorbar(im4, ax=axes_r[0], label='Densidade (kg/m³)')

    im5 = axes_r[1].imshow(rhoint, aspect='auto', cmap='viridis', vmin=min_rho, vmax=max_rho, extent=eixo)
    axes_r[1].set_title(f'Inversão com Interpolação - Densidade (SNR {SNR_dB}dB)', fontweight='bold')
    axes_r[1].set_ylabel('Profundidade (km)')
    fig_r.colorbar(im5, ax=axes_r[1], label='Densidade (kg/m³)')

    im6 = axes_r[2].imshow(rel_erro_rho, aspect='auto', cmap='turbo', vmin=0, vmax=100, extent=eixo)
    axes_r[2].set_title('Erro (%)', fontweight='bold')
    axes_r[2].set_xlabel('X (km)')
    axes_r[2].set_ylabel('Profundidade (km)')
    fig_r.colorbar(im6, ax=axes_r[2], label='Erro (%)')

    fig_r.tight_layout()
    fig_r.savefig(f'erro2_marmousi_densidade_{N_tiros}_SNR{SNR_dB}.png', dpi=300)
    plt.close(fig_r)

    # Visualização - Impedância
    print("Gerando Imagem - Impedância")
    fig_z, axes_z = plt.subplots(3, 1, figsize=(14, 12))
    min_Z, max_Z = np.min(Zm_suav), np.max(Zm_suav)

    im7 = axes_z[0].imshow(Zm_suav, aspect='auto', cmap='magma', vmin=min_Z, vmax=max_Z, extent=eixo)
    axes_z[0].set_title('Marmousi Suavizado - Impedância', fontweight='bold')
    axes_z[0].set_ylabel('Profundidade (km)')
    fig_z.colorbar(im7, ax=axes_z[0], label='Impedância (kg/(m²s))')

    im8 = axes_z[1].imshow(Zint, aspect='auto', cmap='magma', vmin=min_Z, vmax=max_Z, extent=eixo)
    axes_z[1].set_title(f'Inversão Direta com Interpolação - Impedância (SNR {SNR_dB}dB)', fontweight='bold')
    axes_z[1].set_ylabel('Profundidade (km)')
    fig_z.colorbar(im8, ax=axes_z[1], label='Impedância (kg/(m²s))')

    im9 = axes_z[2].imshow(rel_erro_Z, aspect='auto', cmap='turbo', vmin=0, vmax=100, extent=eixo)
    axes_z[2].set_title('Erro (%)', fontweight='bold')
    axes_z[2].set_xlabel('X (km)')
    axes_z[2].set_ylabel('Profundidade (km)')
    fig_z.colorbar(im9, ax=axes_z[2], label='Erro (%)')

    fig_z.tight_layout()
    fig_z.savefig(f'erro2_marmousi_impedancia_{N_tiros}_SNR{SNR_dB}.png', dpi=300)
    plt.close(fig_z)

    print("Pronto!")