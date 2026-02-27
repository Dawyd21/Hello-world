"""
Détection automatique du seuil pour les reflets de bulles dans une image en niveaux de gris.

Les reflets de bulles sont des zones très lumineuses (hautes valeurs d'intensité)
sur fond plus sombre. On cherche donc un seuil dans la queue haute de l'histogramme.

Méthodes implémentées :
    1. Otsu         – seuil global classique (séparation variance inter-classe max)
    2. Triangle     – adapté aux histogrammes avec un pic dominant et une queue claire
    3. Percentile   – seuil basé sur un quantile (ex. 95e, 97e, 99e percentile)
    4. Isodata      – seuil itératif (méthode des moyennes)
    5. auto_bubble  – pipeline recommandé : Triangle ou Otsu sur la partie haute
"""

import numpy as np


# ---------------------------------------------------------------------------
# Utilitaires internes
# ---------------------------------------------------------------------------

def _histogram(image: np.ndarray, nbins: int = 256):
    """Retourne (counts, bin_centers) pour une image uint8 ou float [0,1]."""
    image = np.asarray(image, dtype=float)
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    counts, edges = np.histogram(image.ravel(), bins=nbins, range=(0, 256))
    centers = (edges[:-1] + edges[1:]) / 2
    return counts, centers


# ---------------------------------------------------------------------------
# Méthode 1 : Otsu
# ---------------------------------------------------------------------------

def otsu_threshold(image: np.ndarray) -> float:
    """
    Seuil de binarisation d'Otsu (maximisation de la variance inter-classe).

    Paramètres
    ----------
    image : np.ndarray
        Image en niveaux de gris (uint8 ou float normalisé).

    Retour
    ------
    float : valeur de seuil dans [0, 255].
    """
    counts, centers = _histogram(image)
    total = counts.sum()
    if total == 0:
        raise ValueError("Image vide.")

    w_b = 0.0
    sum_b = 0.0
    sum_total = np.dot(counts, centers)
    max_var = 0.0
    best_t = 0.0

    for i, (cnt, c) in enumerate(zip(counts, centers)):
        w_b += cnt
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += cnt * c
        mean_b = sum_b / w_b
        mean_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (mean_b - mean_f) ** 2
        if var > max_var:
            max_var = var
            best_t = c

    return float(best_t)


# ---------------------------------------------------------------------------
# Méthode 2 : Triangle
# ---------------------------------------------------------------------------

def triangle_threshold(image: np.ndarray) -> float:
    """
    Méthode du triangle (Zack 1977).

    Trace une droite entre le pic de l'histogramme et l'extrémité haute,
    puis cherche le point le plus éloigné de cette droite.
    Particulièrement efficace pour les images avec un fond dominant et
    des reflets rares très brillants.

    Paramètres
    ----------
    image : np.ndarray

    Retour
    ------
    float : valeur de seuil dans [0, 255].
    """
    counts, centers = _histogram(image)

    # Pic de l'histogramme (fond dominant)
    peak_idx = int(np.argmax(counts))

    # On travaille sur la partie droite (pixels clairs = reflets)
    right_counts = counts[peak_idx:]
    right_centers = centers[peak_idx:]

    if len(right_counts) < 2:
        return float(centers[peak_idx])

    # Extrémité haute : dernier bin non nul
    nonzero = np.nonzero(right_counts)[0]
    if len(nonzero) == 0:
        return float(centers[peak_idx])
    end_idx = int(nonzero[-1])

    x1, y1 = 0, float(right_counts[0])           # pic
    x2, y2 = end_idx, float(right_counts[end_idx])  # extrémité haute

    # Distance de chaque point à la droite (x1,y1)-(x2,y2)
    xs = np.arange(end_idx + 1, dtype=float)
    ys = right_counts[:end_idx + 1].astype(float)

    # Formule : d = |( y2-y1)*x - (x2-x1)*y + x2*y1 - y2*x1 | / norm
    norm = np.hypot(y2 - y1, x2 - x1)
    if norm == 0:
        return float(right_centers[0])

    distances = np.abs((y2 - y1) * xs - (x2 - x1) * ys + x2 * y1 - y2 * x1) / norm
    best_local = int(np.argmax(distances))
    threshold_idx = peak_idx + best_local

    return float(centers[min(threshold_idx, len(centers) - 1)])


# ---------------------------------------------------------------------------
# Méthode 3 : Percentile
# ---------------------------------------------------------------------------

def percentile_threshold(image: np.ndarray, percentile: float = 97.0) -> float:
    """
    Seuil basé sur un percentile de l'histogramme des intensités.

    Pour les reflets de bulles (zones très brillantes et peu nombreuses)
    les valeurs typiques sont 95, 97 ou 99.

    Paramètres
    ----------
    image      : np.ndarray
    percentile : float – quantile cible en % (défaut 97).

    Retour
    ------
    float : valeur de seuil dans [0, 255].
    """
    if not (0 < percentile < 100):
        raise ValueError("percentile doit être dans ]0, 100[.")
    flat = np.asarray(image, dtype=float).ravel()
    if flat.max() <= 1.0:
        flat = flat * 255.0
    return float(np.percentile(flat, percentile))


# ---------------------------------------------------------------------------
# Méthode 4 : Isodata (Ridler & Calvard 1978)
# ---------------------------------------------------------------------------

def isodata_threshold(image: np.ndarray, max_iter: int = 500) -> float:
    """
    Méthode Isodata : le seuil est la moyenne des moyennes des deux classes,
    itérée jusqu'à convergence.

    Paramètres
    ----------
    image    : np.ndarray
    max_iter : int – nombre maximum d'itérations.

    Retour
    ------
    float : valeur de seuil dans [0, 255].
    """
    counts, centers = _histogram(image)
    t = float(centers[len(centers) // 2])  # départ : milieu de la plage

    for _ in range(max_iter):
        mask_low = centers <= t
        mask_high = centers > t

        cnt_low = counts[mask_low].sum()
        cnt_high = counts[mask_high].sum()

        if cnt_low == 0 or cnt_high == 0:
            break

        mean_low = np.dot(counts[mask_low], centers[mask_low]) / cnt_low
        mean_high = np.dot(counts[mask_high], centers[mask_high]) / cnt_high

        t_new = (mean_low + mean_high) / 2.0
        if abs(t_new - t) < 0.5:
            break
        t = t_new

    return float(t)


# ---------------------------------------------------------------------------
# Pipeline recommandé : auto_bubble
# ---------------------------------------------------------------------------

def auto_bubble_threshold(
    image: np.ndarray,
    method: str = "triangle",
    percentile: float = 97.0,
) -> dict:
    """
    Pipeline principal pour détecter les reflets de bulles.

    Stratégie
    ---------
    Les reflets sont des zones très lumineuses (haute intensité).
    On calcule un seuil automatique, puis on binarise :
        masque = image >= seuil  →  True = reflet de bulle.

    Paramètres
    ----------
    image      : np.ndarray  – image 2-D en niveaux de gris.
    method     : str         – "triangle" | "otsu" | "percentile" | "isodata"
    percentile : float       – utilisé uniquement si method="percentile".

    Retour
    ------
    dict avec les clés :
        "threshold"   : float – valeur du seuil calculé
        "mask"        : np.ndarray bool – True sur les reflets de bulles
        "method"      : str   – méthode utilisée
        "image_norm"  : np.ndarray uint8 – image normalisée [0-255]
    """
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError("L'image doit être en 2D (niveaux de gris).")

    # Normalisation vers [0, 255]
    if img.max() <= 1.0:
        img_u8 = (img * 255).astype(np.uint8)
    else:
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    methods = {
        "triangle":   lambda: triangle_threshold(img_u8),
        "otsu":       lambda: otsu_threshold(img_u8),
        "percentile": lambda: percentile_threshold(img_u8, percentile),
        "isodata":    lambda: isodata_threshold(img_u8),
    }
    if method not in methods:
        raise ValueError(f"Méthode inconnue '{method}'. Choisir parmi {list(methods)}.")

    threshold = methods[method]()
    mask = img_u8 >= threshold

    return {
        "threshold":  threshold,
        "mask":       mask,
        "method":     method,
        "image_norm": img_u8,
    }


# ---------------------------------------------------------------------------
# Démonstration (sans dépendances externes)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Image synthétique : fond gris + quelques reflets très lumineux
    H, W = 200, 200
    image = rng.integers(40, 120, size=(H, W), dtype=np.uint8)  # fond

    # Insertion de reflets brillants (cercles simulés)
    for cx, cy, r in [(60, 60, 8), (140, 80, 5), (100, 150, 10)]:
        for y in range(H):
            for x in range(W):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                    image[y, x] = rng.integers(210, 256)

    print("=== Détection automatique des reflets de bulles ===\n")
    print(f"Image : {H}x{W}  |  min={image.min()}  max={image.max()}  "
          f"mean={image.mean():.1f}\n")

    for m in ("triangle", "otsu", "isodata", "percentile"):
        kwargs = {"percentile": 97.0} if m == "percentile" else {}
        result = auto_bubble_threshold(image, method=m, **kwargs)
        nb = result["mask"].sum()
        pct = 100 * nb / image.size
        print(f"[{m:>10s}]  seuil = {result['threshold']:6.1f}  "
              f"→  {nb:5d} pixels détectés  ({pct:.2f} %)")
