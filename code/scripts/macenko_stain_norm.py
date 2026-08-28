"""
Macenko (2009) H&E stain normalization, applied on-the-fly (not precomputed
to a second copy on disk -- ~350,600 tiles at the current tile resolution
would roughly double the ~140GB already used, and the external drive has
already shown it can be unstable under long I/O-heavy jobs; on-the-fly
normalization in the data loader avoids both).

Standard reference stain vectors / max concentrations (used by most public
Macenko implementations, e.g. schaugf/HEnorm_python) are used as the
normalization target, rather than a project-specific reference tile, so
normalized tiles land on a fixed, reproducible target regardless of which
tile happens to get picked as a "reference" -- avoids the target itself
drifting if the reference tile choice ever changes.
"""
import numpy as np

# Reference H&E stain vectors (columns = Hematoxylin, Eosin) and max stain
# concentrations, in optical-density space. Standard literature defaults.
HE_REF = np.array([[0.5626, 0.2159],
                    [0.7201, 0.8012],
                    [0.4062, 0.5581]])
MAX_C_REF = np.array([1.9705, 1.0308])


def macenko_normalize(img, Io=240, alpha=1, beta=0.15,
                       HERef=HE_REF, maxCRef=MAX_C_REF):
    """Normalizes one RGB uint8 tile (H, W, 3) to the reference H&E stain
    space. Returns (normalized_uint8, ok) -- ok=False means there weren't
    enough non-background pixels to fit stable stain vectors (e.g. a
    near-blank tile that slipped past tissue-fraction filtering), in which
    case the ORIGINAL image is returned unchanged rather than an unstable
    or all-black result.
    """
    h, w, c = img.shape
    img_flat = img.reshape(-1, 3).astype(np.float64)

    # RGB -> optical density. Io=240 (not 255) is the standard Macenko
    # choice -- treats near-white as the effective background reference.
    OD = -np.log((img_flat.astype(np.float64) + 1) / Io)

    # Drop background/near-transparent pixels (low optical density).
    OD_hat = OD[~np.any(OD < beta, axis=1)]
    if OD_hat.shape[0] < 100:
        return img, False

    # Eigenvectors of the covariance of the remaining OD pixels; project
    # onto the plane spanned by the two largest eigenvectors.
    try:
        eigvals, eigvecs = np.linalg.eigh(np.cov(OD_hat.T))
    except np.linalg.LinAlgError:
        return img, False
    eigvecs = eigvecs[:, [-1, -2]].copy()  # two largest eigenvalues, descending

    # Sign-fix: eigh's eigenvectors have an arbitrary sign. Without pinning
    # it, the projected point cluster can land straddling the +-pi
    # wraparound boundary of atan2 (confirmed via diagnostic: on a real
    # tile from this dataset, an unfixed sign put 100% of points at
    # phi~=+-pi, so the 1st/99th percentile "extreme angles" were both
    # near the same wraparound point instead of spanning the true ~1-radian
    # cluster width -- collapsing the two stain vectors to nearly the same
    # direction and producing an ill-conditioned, near-singular HE matrix).
    # Matches the convention used by staintools' MacenkoStainExtractor.
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] *= -1
    if eigvecs[0, 1] < 0:
        eigvecs[:, 1] *= -1

    That_hat = OD_hat.dot(eigvecs)
    phi = np.arctan2(That_hat[:, 1], That_hat[:, 0])

    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100 - alpha)

    v_min = eigvecs.dot(np.array([np.cos(min_phi), np.sin(min_phi)]))
    v_max = eigvecs.dot(np.array([np.cos(max_phi), np.sin(max_phi)]))

    # Heuristic: Hematoxylin vector has larger R component than Eosin's.
    if v_min[0] > v_max[0]:
        HE = np.array([v_min, v_max]).T
    else:
        HE = np.array([v_max, v_min]).T

    # Solve for stain concentrations of every pixel (not just the filtered
    # subset) via least squares, then rescale to the reference max
    # concentrations before reconstructing in reference stain space.
    Y = OD.T
    C, *_ = np.linalg.lstsq(HE, Y, rcond=None)
    # Stain concentrations are physically non-negative; unconstrained lstsq
    # can still produce a minority of negative entries (residual noise, not
    # a sign-flip bug -- verified separately). The reference implementation
    # enforces this via a positive-constrained LASSO (needs the `spams`
    # package, which fails to build in this environment); clipping is the
    # standard lightweight substitute used by most spams-free ports.
    C = np.clip(C, 0, None)

    maxC = np.percentile(C, 99, axis=1)
    maxC[maxC == 0] = 1e-6  # guard against a degenerate all-zero channel
    C = C / maxC[:, None] * maxCRef[:, None]

    Inorm = Io * np.exp(-HERef.dot(C))
    Inorm = np.clip(Inorm, 0, 255).astype(np.uint8)
    Inorm = Inorm.T.reshape(h, w, 3)

    return Inorm, True
