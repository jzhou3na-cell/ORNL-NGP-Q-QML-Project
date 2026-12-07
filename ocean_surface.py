import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

def ocean_surface_fourier(
    x, y, t,
    Lx=100.0, Ly=100.0,
    A0=0.0,
    modes=None,
    seed=0
):
    """
    Ocean surface height eta(x,y,t) modeled as a 2D Fourier series:
        eta(x,y,t) = A0 + sum_m A_m cos(kx_m x + ky_m y - omega_m t + phi_m)

    Parameters
    ----------
    x, y : array_like
        Spatial coordinates (can be 1D or 2D grids; must be broadcast-compatible).
    t : float
        Time.
    Lx, Ly : float
        Domain lengths in x and y (sets the Fourier wavenumber grid if modes is None).
    A0 : float
        Mean sea level offset.
    modes : list of dict or None
        Each dict should have keys: 'nx','ny','A','phi' and optionally 'omega'.
        If omega is missing, deep-water dispersion is used:
            omega = sqrt(g * |k|).
    seed : int
        Only used when modes is None (random mode generation).

    Returns
    -------
    eta : ndarray
        Surface elevation at (x,y,t).
    """
    g = 9.81

    x = np.asarray(x)
    y = np.asarray(y)

    if modes is None:
        # Example: build a random set of modes on integer Fourier indices.
        rng = np.random.default_rng(seed)
        nmodes = 64
        nmax = 12

        modes = []
        for _ in range(nmodes):
            nx = rng.integers(-nmax, nmax + 1)
            ny = rng.integers(-nmax, nmax + 1)
            if nx == 0 and ny == 0:
                continue

            kx = 2.0 * np.pi * nx / Lx
            ky = 2.0 * np.pi * ny / Ly
            k = np.sqrt(kx**2 + ky**2)

            # Simple amplitude rolloff (not a physical spectrum, just smooth)
            A = 0.5 * rng.random() * (1.0 / (1.0 + (k * 10.0)**2))
            phi = rng.uniform(0.0, 2.0 * np.pi)
            omega = np.sqrt(g * k)  # deep-water dispersion

            modes.append(dict(nx=nx, ny=ny, A=A, phi=phi, omega=omega))

    eta = np.full(np.broadcast(x, y).shape, A0, dtype=float)

    for m in modes:
        nx, ny = m["nx"], m["ny"]
        A, phi = m["A"], m["phi"]

        kx = 2.0 * np.pi * nx / Lx
        ky = 2.0 * np.pi * ny / Ly
        k = np.sqrt(kx**2 + ky**2)

        omega = m.get("omega", np.sqrt(9.81 * k))  # deep-water if not provided
        eta += A * np.cos(kx * x + ky * y - omega * t + phi)

    return eta

if __name__ == "__main__":
    plt.rcParams.update({'font.size': 15})
    # Domain and grid
    Lx, Ly = 200.0, 200.0
    nxg, nyg = 200, 200

    x = np.linspace(0, Lx, nxg, endpoint=False)
    y = np.linspace(0, Ly, nyg, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="xy")

    # Evaluate surface
    t = 0.0
    eta = ocean_surface_fourier(X, Y, t, Lx=Lx, Ly=Ly, seed=2)

    # 3D plot
    fig = plt.figure(figsize=(9, 11))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, Y, eta,
        rstride=2, cstride=2,
        cmap=cm.viridis,
        linewidth=0, antialiased=True
    )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("η (m)")
    ax.set_title("3D Fourier-series ocean surface")

    fig.colorbar(surf, ax=ax, shrink=0.2, pad=0.08, label="η (m)")
    ax.set_box_aspect((Lx, Ly, np.ptp(eta) * 20 if np.ptp(eta) > 0 else 1.0))  # nicer aspect
    plt.tight_layout()
    plt.show()
    save_fig = input("Save figure? (y/n): ").strip().lower()
    if save_fig == "y":
        plt.savefig("ocean_surface.png", dpi=300, bbox_inches="tight")
