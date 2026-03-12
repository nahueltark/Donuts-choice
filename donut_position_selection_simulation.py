# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 10:16:19 2026

@author: Nahuel
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import shift

donas = [np.load(f"Dona_{i}.npy") for i in range(1,5)]
print("Donut Size px:", donas[0].shape)

L = 100 #px = nm
N_ph = 20000 #número defotones por localización
SBR = 512
N_loc = 432 #número de localizaciones

K = 4 # number of excitation beams
θ = {}
pos_nm = {}
for k in np.arange(0, 3):
    θ[k] = np.pi * 2 * k / 3
    pos_nm[k] = np.array([np.cos(θ[k]), np.sin(θ[k])])*L/2
pos_nm[K-1] = np.array([0, 0])

def detect_donut_minimum(image, window_size):
    """
    Detecta el mínimo de intensidad en una ventana centrada de la imagen
    Parameters
    ----------
    image : 2D numpy array
        Imagen de la dona
    window_size : int
        Tamaño de la ventana centrada donde buscar el mínimo
    Returns
    -------
    (y, x) : tuple
        Coordenadas del mínimo en la imagen original
    """

    h, w = image.shape
    cy = h // 2
    cx = w // 2

    half = window_size // 2
    window = image[cy-half:cy+half, cx-half:cx+half]
    min_idx = np.argmin(window)
    wy, wx = np.unravel_index(min_idx, window.shape)

    y = cy - half + wy
    x = cx - half + wx

    return y, x #en NumPy las imágenes se indexan como [fila, columna]


def plot_donut_minima(donas, window_size=400, origin='lower'):
    """
    Plotea las donas en una grilla 2x2 y marca el mínimo en cada una.
    
    Parameters
    ----------
    donas : list of np.ndarray
        Lista con las imágenes de las donas
    window_size : int
        Tamaño de la ventana donde buscar el mínimo en pixeles
    origin : str, 'upper' o 'lower'
        Origen del eje Y en la visualización
    """
    fig, axes = plt.subplots(2, 2, figsize=(6,6))
    
    # Colores para cada dona
    colores = ['red', 'blue', 'green', 'orange']

    for i, ax in enumerate(axes.flat):
        img = donas[i]
        y_min, x_min = detect_donut_minimum(img, window_size=window_size)
        print(f"Donut {i+1} minimum px at: x={x_min:3.0f}, y={y_min:3.0f}")
        
        ax.imshow(img, cmap='inferno', origin=origin)
        ax.scatter(x_min, y_min, 
                  color=colores[i],  # Color específico para cada dona
                  s=50, 
                  edgecolors='black', 
                  linewidth=0.5)
        ax.set_title(f"Dona {i+1}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def aplicar_rotacion(pos_nm, angulo_grados):
    """
    Aplica una rotación en grados a las posiciones
    
    Parameters
    ----------
    pos_nm : dict
        Diccionario de posiciones
    angulo_grados : float
        Ángulo de rotación en grados
        
    Returns
    -------
    pos_nm_rotado : dict
        Posiciones rotadas
    """
    angulo_rad = np.radians(angulo_grados)
    rotacion = np.array([[np.cos(angulo_rad), -np.sin(angulo_rad)],
                         [np.sin(angulo_rad), np.cos(angulo_rad)]])
    
    pos_nm_rotado = {}
    for k, v in pos_nm.items():
        pos_nm_rotado[k] = rotacion @ v
    
    return pos_nm_rotado

def center_donuts(donas, pos_nm, pixel_size_nm=1, window_size=400):
    """
    Centra las imágenes de donas para que su mínimo coincida con pos_nm.
    Parameters
    ----------
    donas : list of np.ndarray
        imágenes de donas
    pos_nm : dict
        posiciones objetivo en nm
    pixel_size_nm : float
        tamaño de pixel en nm
    window_size : int
        ventana para detectar el mínimo
    """
    centered = []

    h, w = donas[0].shape
    cy, cx = h//2, w//2

    for k, img in enumerate(donas):

        y_min, x_min = detect_donut_minimum(img, window_size)

        target_nm = pos_nm[k]
        target_px = target_nm / pixel_size_nm

        tx = cx + target_px[0]
        ty = cy + target_px[1]

        shift_x = int(round(tx - x_min))
        shift_y = int(round(ty - y_min))

        shifted = np.roll(img, shift_y, axis=0)
        shifted = np.roll(shifted, shift_x, axis=1)

        centered.append(shifted)

    return centered

def center_donuts_overlap(donas, pos_nm, pixel_size_nm=1, window_size=400):

    shifted_images = []
    shifts = []

    h, w = donas[0].shape
    cy, cx = h//2, w//2

    # calcular shifts
    for k, img in enumerate(donas):

        y_min, x_min = detect_donut_minimum(img, window_size)

        target_nm = pos_nm[k]
        target_px = target_nm / pixel_size_nm

        tx = cx + target_px[0]
        ty = cy + target_px[1]

        shift_x = tx - x_min
        shift_y = ty - y_min

        shifts.append((shift_y, shift_x))

        shifted = shift(img, shift=(shift_y, shift_x), mode='constant', cval=np.nan)
        shifted_images.append(shifted)

    shifted_images = np.array(shifted_images)

    # calcular máscara de superposición válida
    valid_mask = ~np.isnan(shifted_images)

    common_mask = np.all(valid_mask, axis=0)

    ys, xs = np.where(common_mask)

    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()

    cropped = shifted_images[:, y0:y1+1, x0:x1+1]

    return cropped

def permute_donuts(donas, permutation):
    """
    Reordena las donas según una permutación.

    Parameters
    ----------
    donas : list
        Lista de imágenes de donas
    permutation : list
        Orden nuevo de las donas

    Returns
    -------
    new_donas : list
        Donas reordenadas
    """

    new_donas = [donas[i] for i in permutation]

    return new_donas



def crb_minflux(K, PSF, SBR, px_nm, size_nm_x, size_nm_y, N):
    
    """
    
    Cramer-Rao Bound for a given MINFLUX experiment using the most analytical result 
    (S26, 10.1126/science.aak9913)
    
    Input
    ----------
    K : int, number of excitation beams
    PSF : (K, size, size) array, experimental or simulated PSF 
    SBR : float, signal to background ratio
    px_nm : pixel of the grid in nm
    size_nm : size of the grid in nm
    N : total number of photons

  
    
    Output 3: Fr, Σ_CRB, σ_CRB, Fp, Σ_CRB_p, σ_CRB_p
    """
    
    # size of the σ_CRB matrix in px and dimension d=2
    size_x = int(size_nm_x/px_nm)
    size_y = int(size_nm_y/px_nm)
    d = 2
    eps = 1e-12
    # size of the (x,y) grid
    dx = px_nm
    dy = px_nm
                
    # define different arrays needed to compute CR
    
    p, λ, p_safe, dpdx, dpdy, A, B, C, D = (np.zeros((K, size_x, size_y)) for i in range(9))
    # normalization of PSF to Ns = N*(SBR/(SBR+1))

    for i in range(K):

        λ[i, :, :] = N*(SBR/(SBR+1)) * (PSF[i, :, :]/np.sum(PSF, axis=0))
        
    # λb using the approximation in Balzarotti et al, (S29)
        
    λb = np.sum(λ[:, int(size_x/2), int(size_y/2)])/(K*SBR)
    # probabilities in each (x,y)
    
    for i in np.arange(K):
        
        # probability arrays
        p[i, :, :] = (λ[i, :, :] + λb)/(K*λb + np.sum(λ, axis=0))
                                            
        # gradient of ps in each (x,y)
        dpdy[i, :, :], dpdx[i, :, :] = np.gradient(p[i, :, :], -dy, dx)
       
        p_safe[i, :, :] = p[i, :, :] + eps
        # terms needed to compute CR bound in aeach (x,y)
        
        # A[i, :, :] = (1/p[i, :, :]) * dpdx[i, :, :]**2
        # B[i, :, :] = (1/p[i, :, :]) * dpdy[i, :, :]**2
        # C[i, :, :] = (1/p[i, :, :]) *(dpdx[i, :, :] * dpdy[i, :, :])
        # D[i, :, :] = (1/p[i, :, :]) * (dpdx[i, :, :]**2 + dpdy[i, :, :]**2)
        
        
        A[i, :, :] = (1/p_safe[i, :, :]) * dpdx[i, :, :]**2
        B[i, :, :] = (1/p_safe[i, :, :]) * dpdy[i, :, :]**2
        C[i, :, :] = (1/p_safe[i, :, :]) *(dpdx[i, :, :] * dpdy[i, :, :])
        D[i, :, :] = (1/p_safe[i, :, :]) * (dpdx[i, :, :]**2 + dpdy[i, :, :]**2)
        
    # sigma Cramer-Rao numerator and denominator    
    E = np.sum(D, axis=0) 
    F = (np.sum(A, axis=0) * np.sum(B, axis=0)) - np.sum(C, axis=0)**2
    
    σ_CRB = np.sqrt(1/(d*N))*np.sqrt(E/F)
            
    return σ_CRB

def plot_crb_with_minima(CRB, donas, window_size=200, vmin=0, vmax=20, title='MINFLUX CRB'):
    """
    Grafica el CRB y marca los mínimos de las donas
    
    Parameters
    ----------
    CRB : 2D numpy array
        Mapa de Cramer-Rao Bound
    donas : list
        Lista de imágenes de las donas
    window_size : int
        Tamaño de ventana para detectar mínimos
    vmin, vmax : float
        Límites para la escala de color
    title : str
        Título del gráfico
    """
    plt.figure(figsize=(8, 6))
    
    # Graficar CRB
    im = plt.imshow(CRB, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
    plt.colorbar(im, label='σ_CRB (nm)')
    
    # Detectar y marcar mínimos de cada dona
    colores = ['red', 'blue', 'green', 'orange']
    # marcadores = ['o', 's', '^', 'D']
    
    # print("Mínimos de las donas (en píxeles):")
    for i, dona in enumerate(donas):
        y_min, x_min = detect_donut_minimum(dona, window_size=window_size)
        # print(f"  Dona {i+1}: ({x_min:.1f}, {y_min:.1f})")
        
        plt.scatter(x_min, y_min, 
                   color=colores[i % len(colores)], 
                   # marker=marcadores[i % len(marcadores)],
                   s=50, 
                    label=f'Dona {i+1} min',
                   # edgecolors='white', 
                   linewidth=1.5,
                   zorder=5)
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper right')
    plt.title(title)
    plt.xlabel('x (píxeles)')
    plt.ylabel('y (píxeles)')
    plt.tight_layout()
    plt.show()
    
    return


# # Para verificar las donas
plot_donut_minima(donas, window_size=200)
CRB = crb_minflux(K, np.array(donas), SBR, px_nm=1, size_nm_x=donas[0].shape[0], size_nm_y=donas[0].shape[1], N=N_ph)
plot_crb_with_minima(CRB, donas, window_size=200, vmin=0, vmax=20)


# perm = [0,1,2,3]
# perm = [1,3,2,0]
# donas_permu = permute_donuts(donas, perm)
# CRB = crb_minflux(K, np.array(donas_permu), SBR, px_nm=1, size_nm_x=donas[0].shape[0], size_nm_y=donas[0].shape[1], N=N_ph)
# plot_donut_minima(donas_permu, window_size=200)
# plot_crb_with_minima(CRB, donas_permu, window_size=200, vmin=0, vmax=20)

# pos_nm = aplicar_rotacion(pos_nm, 30)
# donas_centered = center_donuts_overlap(donas, pos_nm, pixel_size_nm=1, window_size=200)
# # plot_donut_minima(donas_centered, window_size=200)
# CRB = crb_minflux(K,donas_centered,SBR,px_nm=1, size_nm_x=donas_centered[0].shape[0], size_nm_y=donas_centered[0].shape[1], N=N_ph)
# plot_crb_with_minima(CRB, donas_centered, window_size=200, vmin=0, vmax=20)

# perm = [3,1,0,2]
# pos_nm = aplicar_rotacion(pos_nm, 30)
# donas_centered = center_donuts_overlap(permute_donuts(donas, perm), pos_nm, pixel_size_nm=1, window_size=200)
# # plot_donut_minima(donas_centered, window_size=200)
# CRB = crb_minflux(K,donas_centered,SBR,px_nm=1, size_nm_x=donas_centered[0].shape[0], size_nm_y=donas_centered[0].shape[1], N=N_ph)
# plot_crb_with_minima(CRB, donas_centered, window_size=200, vmin=0, vmax=20)



def simulate_detection_with_donuts(PSFs, beam_centers, 
                                  N, SBR, M=1):
    """
    Simula detección MINFLUX usando donas cargadas
    
    Parameters
    ----------
    donas : list of np.ndarray
        Lista de imágenes de donas
    beam_centers : np.ndarray
        Posiciones de los centros de las donas en px
    N : int
        Fotones totales por medición
    SBR : float
        Signal-to-background ratio
    M : int
        Número de mediciones por posición
    
    Returns
    -------
    results : dict
        Resultados de la simulación
    """
    
    K = PSFs.shape[0]
    size_y, size_x = PSFs[0].shape
    half_size = size_x // 2
    
    # =========================================================================
    # 1. PRE-CÁLCULO DE PROBABILIDADES Y LOG-PROBABILIDADES
    # =========================================================================
    r0[0], r0[1] = true_pos
    for i in range(K):
        λ[i] = PSFs[i, r0[0], r0[1]]
    normλ = np.sum(λ)
    p = λ / normλ
    λ_s = N * (SBR / (SBR + 1)) * p_norm
    λ_b = N * (1 / (SBR + 1)) / k_total
    n_array = np.random.poisson(λ_s) + np.random.poisson(λ_b)
    
    
    normPSF = np.sum(PSFs, axis=0)
    # Vector de probabilidades:
    prob = (SBR / (SBR + 1)) * PSFs / normPSF + (1 / (SBR + 1)) * (1 / K)
    logP = np.log(prob[:, :, :, z_plane])
    
    r0_px, _ = tools.pos_MINFLUX(n_array, logP, K=K,  prior=None)
    
    results = {
        'true_positions': [],      # Posiciones reales (px)
        'estimated_positions': [], # Posiciones estimadas por MLE (px)
        'photons': [],             # Fotones detectados en cada medición
        'SBR': [],         # Función de likelihood para cada medición
    }
    
    results['true_positions'].append(true_pos)
    results['estimated_positions'].append(r0_px)
    results['photons'].append(np.array(n_array))
    results['SBR'].append(SBR)
    
    return results
        


def simulate_detection_with_donuts(PSFs, beam_centers, scan_positions,
                                  N, SBR, M=1):
    """
    Simula detección MINFLUX usando donas cargadas
    
    Parameters
    ----------
    PSFs : np.ndarray
        Array de donas (K, size_y, size_x)
    beam_centers : np.ndarray
        Posiciones de los centros de las donas en px (K, 2)
    scan_positions : list or np.ndarray
        Lista de posiciones a simular [(x1,y1), (x2,y2), ...] en px
    N : int
        Fotones totales por medición
    SBR : float
        Signal-to-background ratio
    M : int
        Número de mediciones por posición (repeticiones)
    
    Returns
    -------
    results : dict
        Resultados de la simulación
    """
    
    K = PSFs.shape[0]
    size_y, size_x = PSFs[0].shape
    half_size = size_x // 2
    k_total = K  # número total de donas
    
    # =========================================================================
    # 1. PRE-CÁLCULO DE PROBABILIDADES Y LOG-PROBABILIDADES
    # =========================================================================
    
    # Normalizar PSFs (intensidad total en cada posición)
    normPSF = np.sum(PSFs, axis=0)  # (size_y, size_x)
    normPSF_safe = np.where(normPSF > 0, normPSF, 1)
    
    # Vector de probabilidades para CADA posición del espacio
    # prob[i, y, x] = P(detectar en dona i | emisor en (x,y))
    prob = (SBR / (SBR + 1)) * (PSFs / normPSF_safe) + (1 / (SBR + 1)) * (1 / K)
    
    # Log-probabilidades (para MLE)
    logP = np.log(prob + 1e-12)  # (K, size_y, size_x)
    
    # =========================================================================
    # 2. SIMULACIÓN
    # =========================================================================
    
    results = {
        'true_positions': [],      # Posiciones reales (px) - UNA por punto de grilla
        'estimated_positions': [], # Lista de M estimaciones para CADA true_pos
        'photons': [],             # Fotones detectados (M x K) para CADA true_pos
        'SBR': SBR,
        'N': N,
        'M': M,
        'beam_centers': beam_centers
    }
    
    for pos_idx, true_pos in enumerate(tqdm(scan_positions, desc="Simulating positions")):
        
        # Convertir posición (x,y) en px a índices de la imagen
        x_px, y_px = true_pos
        xi = int(np.clip(round(x_px + half_size), 0, size_x - 1))
        yi = int(np.clip(round(half_size - y_px), 0, size_y - 1))
        
        # =================================================================
        # Obtener λ (intensidad) para cada dona en esta posición
        # =================================================================
        λ = np.zeros(K)
        for i in range(K):
            λ[i] = PSFs[i, yi, xi]  # PSFs[i, y, x] con y primero!
        
        # Normalizar λ para obtener probabilidades de emisión
        normλ = np.sum(λ)
        if normλ > 0:
            p_emit = λ / normλ
        else:
            p_emit = np.ones(K) / K  # Si todo es cero, uniforme
        
        # =================================================================
        # Calcular fotones esperados (señal y fondo)
        # =================================================================
        λ_s = N * (SBR / (SBR + 1)) * p_emit
        λ_b = N * (1 / (SBR + 1)) / k_total
        
        # =================================================================
        # Hacer M mediciones en esta posición
        # =================================================================
        pos_estimates = []
        pos_photons = []
        
        for m in range(M):
            # Generar fotones detectados (Poisson)
            n_array = np.random.poisson(λ_s) + np.random.poisson(λ_b)
            pos_photons.append(n_array)
            
            # Estimar posición con MLE
            mle_idx, likelihood = pos_MINFLUX(n_array, logP, K)
            
            # Convertir índices (y,x) a coordenadas (x,y) en px
            est_x = mle_idx[1] - half_size
            est_y = half_size - mle_idx[0]
            pos_estimates.append([est_x, est_y])
        
        # Guardar resultados para esta posición de la grilla
        results['true_positions'].append(true_pos)
        results['estimated_positions'].append(np.array(pos_estimates))  # (M, 2)
        results['photons'].append(np.array(pos_photons))  # (M, K)
    
    return results

def pos_MINFLUX(n, logP, K,  px_nm=1, prior=None, L=None):
    
    """    
    MINFLUX position estimator (using MLE)
    
    Inputs
    ----------
    n : acquired photon collection (K)
    PSF : array with EBP (K x size x size)
    SBR : estimated (exp) Signal to Bkgd Ratio

    Returns
    -------
    mle_index : position estimator in index coordinates (MLE)
    likelihood : Likelihood function
    
    Parameters 
    ----------
    px_nm : grid px in nm
        
    """

    # log-likelihood function
    l_aux = np.zeros_like(logP)
    for i in np.arange(K):
        l_aux[i] = n[i] * logP[i]
        
    likelihood = np.sum(l_aux, axis = 0)
        
                 
    # maximum likelihood estimator for the position    
    mle_index = np.unravel_index(np.argmax(likelihood, axis=None), 
                                 likelihood.shape)
    #np.argmax: Returns the indices of the maximum values along an axis
    #unravel_index() function converts a flat index or array of flat indices into a tuple of coordinate arrays
    #mle_nm = indexToSpace(mle_index, size, px_nm)

    
    return mle_index, likelihood

