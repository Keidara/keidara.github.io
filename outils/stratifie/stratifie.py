"""Optique en milieu stratifié : réflectance d'un empilement de couches minces (récursion de Parratt)."""
import numpy as np
from matplotlib.patches import Rectangle
from kit import *

UNE, BRAGG = "Couche unique", "Miroir de Bragg"

PARAMS = [
    Select("structure", "Structure", [UNE, BRAGG]),
    Slider("nc", "Indice de la couche", 1.0, 3.0, 1.38, step=0.01, actif=("structure", [UNE]), cache=True),
    Slider("d", "Épaisseur de la couche", 10, 1000, 100, step=1, unit="nm", actif=("structure", [UNE]), cache=True),
    Slider("nH", "Indice fort \(n_H\)", 1.5, 3.5, 2.3, step=0.01, actif=("structure", [BRAGG]), cache=True),
    Slider("nL", "Indice faible \(n_L\)", 1.0, 2.0, 1.45, step=0.01, actif=("structure", [BRAGG]), cache=True),
    Slider("N", "Nombre de paires HL", 1, 15, 6, actif=("structure", [BRAGG]), cache=True),
    Slider("lam0", "Longueur d’onde de conception \(\\lambda_0\)", 400, 800, 550, step=5, unit="nm",
           actif=("structure", [BRAGG]), cache=True),
    Slider("n_inc", "Indice du milieu incident", 1.0, 2.5, 1.0, step=0.01),
    Slider("n_sub", "Indice du substrat", 1.0, 2.5, 1.52, step=0.01),
    Slider("theta", "Angle d’incidence \(\\theta\)", 0, 89, 0, unit="°"),
    Select("pol", "Polarisation", ["s", "p", "Non polarisée"], "Non polarisée"),
    Slider("lam", "Longueur d’onde \(\\lambda\)", 380, 780, 550, unit="nm"),
]

H_, C_, K_ = 6.62607015e-34, 299792458.0, 1.380649e-23
LAM = np.arange(380.0, 781.0)
LAMS = np.linspace(350, 1000, 800)
M_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
POLN = {"s": "polarisation s", "p": "polarisation p", "Non polarisée": "lumière non polarisée"}


def couches(structure, nc, d, nH, nL, N, lam0):
    """Liste (indice, épaisseur en nm) depuis le milieu incident. Bragg : (HL)^N H, couches quart d'onde à λ₀."""
    if structure == UNE:
        return [(nc, float(d))]
    c = []
    for _ in range(int(N)):
        c += [(nH, lam0 / (4 * nH)), (nL, lam0 / (4 * nL))]
    return c + [(nH, lam0 / (4 * nH))]


def reflectance(lam, theta, pol, cs, n0, ns):
    """Réflectance R = |X₀|² par la récursion de Parratt. lam (nm) ou theta (°) peut être un tableau."""
    lam = np.asarray(lam, float)
    n = [n0] + [c[0] for c in cs] + [ns]
    d = [0.0] + [c[1] for c in cs] + [0.0]
    s = n0 * np.sin(np.radians(theta))                       # invariant de Snell : n sin θ
    cs_ = [np.sqrt(1 - (s / nj) ** 2 + 0j) for nj in n]      # cos θ_j (imaginaire pur si onde évanescente)

    def coef(p):
        X = np.zeros(np.broadcast(lam, s).shape, complex)    # rien au-delà du substrat
        for j in range(len(n) - 2, -1, -1):
            a, b = n[j] * cs_[j], n[j + 1] * cs_[j + 1]
            if p:
                r = (n[j + 1] * cs_[j] - n[j] * cs_[j + 1]) / (n[j + 1] * cs_[j] + n[j] * cs_[j + 1])
            else:
                r = (a - b) / (a + b)
            ph = np.exp(4j * np.pi * n[j + 1] * d[j + 1] * cs_[j + 1] / lam)    # e^{2iβ}
            X = (r + X * ph) / (1 + r * X * ph)
        return np.abs(X) ** 2

    if pol == "s":
        return coef(False)
    if pol == "p":
        return coef(True)
    return 0.5 * (coef(False) + coef(True))


def planck(lam_nm, T):
    lam = np.asarray(lam_nm, float) * 1e-9
    return 2 * H_ * C_ ** 2 / lam ** 5 / np.expm1(H_ * C_ / (lam * K_ * T))


SOL = planck(LAM, 5772.0)
SOL = SOL / SOL.max()


def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    """Fonctions colorimétriques CIE 1931 (approximation de Wyman, Sloan et Shirley)."""
    x = 1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7) - 0.065 * _g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def _rgb_lin(S):
    return M_SRGB @ np.array([np.sum(S * c) for c in cmf(LAM)])


BLANC = _rgb_lin(SOL)


def couleur(S):
    """Couleur sRGB d'un spectre, l'éclat compris, relativement à la lumière incidente (blanche)."""
    rgb = np.clip(_rgb_lin(S) / BLANC, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def lambda_vers_rgb(nm):
    if nm < 440:   r, g, b = (440 - nm) / 60, 0, 1
    elif nm < 490: r, g, b = 0, (nm - 440) / 50, 1
    elif nm < 510: r, g, b = 0, 1, (510 - nm) / 20
    elif nm < 580: r, g, b = (nm - 510) / 70, 1, 0
    elif nm < 645: r, g, b = 1, (645 - nm) / 65, 0
    else:          r, g, b = 1, 0, 0
    return np.array([r, g, b])


def fig_structure(fig, structure, nc, d, nH, nL, N, lam0, n_inc, n_sub):
    ax = fig.subplots()
    cs = couches(structure, nc, d, nH, nL, N, lam0)
    H = sum(c[1] for c in cs)
    h0 = max(0.3 * H, 80.0)

    def teinte(n):
        u = min(max((n - 1) / 2.5, 0), 1)
        return tuple((1 - u) * np.array([.93, .95, 1.0]) + u * np.array([.15, .35, .85]))

    blocs, z = [(n_inc, -h0, h0, "milieu incident")], 0.0
    for n_, e in cs:
        blocs.append((n_, z, e, None))
        z += e
    blocs.append((n_sub, z, h0, "substrat"))
    for n_, z0, h, nom in blocs:
        ax.add_patch(Rectangle((0, z0), 1, h, facecolor=teinte(n_), edgecolor="0.4", lw=0.8))
        if nom:
            ax.text(0.5, z0 + h / 2, f"{nom} : n = {n_:.2f}", ha="center", va="center", fontsize=10, color="black")
        elif len(cs) <= 6:
            ax.text(1.03, z0 + h / 2, f"n = {n_:.2f}, {h:.0f} nm", va="center", fontsize=10)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(H + h0, -h0)
    ax.set_xticks([])
    ax.set_ylabel("Profondeur z (nm)")
    if structure == UNE:
        ax.set_title(f"Une couche de {d} nm (plus l’indice est élevé, plus le bleu est foncé)")
    else:
        ax.set_title(f"{N} paires HL puis une couche H : {len(cs)} couches quart d’onde, {H:.0f} nm au total")


def fig_spectre(fig, structure, nc, d, nH, nL, N, lam0, n_inc, n_sub, theta, pol, lam):
    ax = fig.subplots()
    cs = couches(structure, nc, d, nH, nL, N, lam0)
    R = 100 * reflectance(LAMS, theta, pol, cs, n_inc, n_sub)
    R0 = 100 * reflectance(LAMS, theta, pol, [], n_inc, n_sub)
    top = min(105.0, max(1.15 * R.max(), 1.15 * R0.max(), 5.0))
    ax.imshow(np.array([[lambda_vers_rgb(x) for x in LAM]]), extent=[380, 780, 0, top], aspect="auto", alpha=0.3, zorder=0)
    ax.plot(LAMS, R0, "--", color="0.5", lw=1.5, label="sans les couches (interface seule)")
    ax.plot(LAMS, R, color="C0", lw=2.2, label="avec l’empilement")
    r = float(reflectance(lam, theta, pol, cs, n_inc, n_sub)) * 100
    ax.axvline(lam, ls=":", color="C1")
    ax.plot([lam], [r], "o", color="C3", ms=9)
    ax.set_xlim(350, 1000)
    ax.set_ylim(0, top)
    ax.set_xlabel("Longueur d’onde (nm)")
    ax.set_ylabel("Réflectance R (%)")
    ax.set_title(f"R = {r:.1f} % à {lam} nm ({POLN[pol]}, θ = {theta}°)")
    ax.legend(loc="upper right", fontsize=9)


def fig_angle(fig, structure, nc, d, nH, nL, N, lam0, n_inc, n_sub, theta, pol, lam):
    ax = fig.subplots()
    cs = couches(structure, nc, d, nH, nL, N, lam0)
    a = np.linspace(0, 89.5, 500)
    for p, col, nom in (("s", "C0", "polarisation s"), ("p", "C1", "polarisation p"), ("Non polarisée", "0.5", "non polarisée")):
        ax.plot(a, 100 * reflectance(lam, a, p, cs, n_inc, n_sub), color=col, lw=2 if p != "Non polarisée" else 1.5,
                ls="--" if p == "Non polarisée" else "-", label=nom)
    r = float(reflectance(lam, theta, pol, cs, n_inc, n_sub)) * 100
    ax.plot([theta], [r], "o", color="C3", ms=9)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Angle d’incidence θ (°)")
    ax.set_ylabel("Réflectance R (%)")
    ax.set_title(f"À λ = {lam} nm : R = {r:.1f} % pour θ = {theta}° ({POLN[pol]})")
    ax.legend(loc="upper left", fontsize=9)


def fig_couleur(fig, structure, nc, d, nH, nL, N, lam0, n_inc, n_sub, theta, pol):
    ax = fig.subplots()
    cs = couches(structure, nc, d, nH, nL, N, lam0)
    R = reflectance(LAM, theta, pol, cs, n_inc, n_sub)
    part = float(np.sum(SOL * R) / np.sum(SOL))
    cols = [np.ones(3), couleur(SOL * R), couleur(SOL * (1 - R))]
    noms = ["Lumière incidente\n(blanche)", f"Lumière réfléchie\n{part:.1%} de la puissance",
            f"Lumière transmise\n{1 - part:.1%} de la puissance"]
    ax.imshow(np.array([cols]), aspect="auto", extent=[0, 3, 0, 1])
    for i, (c, nom) in enumerate(zip(cols, noms)):
        clair = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 0.5
        ax.text(i + 0.5, 0.5, nom, ha="center", va="center", fontsize=11, color="black" if clair else "white")
    ax.axis("off")
