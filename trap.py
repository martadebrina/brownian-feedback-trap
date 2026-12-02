"""
Brownian bead in a harmonic trap (a "spring" pulling it back to x = 0).

Force balance (overdamped: the bead is so small that m·a ≈ 0):
    −κx − γv + random force = 0
    v = −(κ/γ)x + noise
    Δx = v·dt = −(κ/γ)·x·dt + noise

So each step:
    new x = old x − (κ/γ)·x·dt + √(2·D·dt)·ξ
            (spring step)        (random kick)

Theory:
    Equipartition: the spring's average energy is ½kT
        ½κ⟨x²⟩ = ½kT  →  ⟨x²⟩ = kT/κ
    Starting from x = 0, the spread grows and then levels off:
        MSD(t) = (kT/κ)·(1 − e^(−2t/τ)),   τ = γ/κ
    At early times this is ≈ 2Dt (the free bead); at late times it flattens at kT/κ.

Units: kT = 1 and γ = 1, so D = kT/γ = 1.

Result: In a harmonic trap, the bead spreads like a free particle at short times, 
then levels off at ⟨x²⟩ = kT/κ (equipartition), with relaxation time τ = γ/κ.
"""

import numpy as np
import matplotlib.pyplot as plt
from random_walk import dt

np.random.seed(0)  # fixed seed so the result is reproducible

# Parameters
gamma = 1.0     # drag coefficient
kT = 1.0        # thermal energy
D = kT / gamma  # diffusion coefficient
kappa = 1.0     # spring stiffness (try 4.0 next)
n_beads = 1000
n_steps = 1000


def trapped_walk_1d(num_steps, D, kappa):
    """Return one bead's position at each time step, starting at x = 0, in a trap of stiffness kappa."""
    positions = np.zeros(num_steps)
    kick_size = np.sqrt(2 * D * dt)

    for i in range(1, num_steps):
        kick = kick_size * np.random.normal()                    # random kick from water molecules
        spring_step = -(kappa / gamma) * positions[i - 1] * dt   # how far the spring moves the bead this step
        positions[i] = positions[i - 1] + spring_step + kick

    return positions


# Simulate: each row of x is one bead's path, each column is one time step
x = np.zeros((n_beads, n_steps))
for i in range(n_beads):
    x[i] = trapped_walk_1d(n_steps, D, kappa)

# MSD: square every position, then average over beads (down each column)
msd = np.mean(x**2, axis=0)
t = np.arange(n_steps) * dt
tau = gamma / kappa

# Number check: average MSD once it has levelled off vs. equipartition
plateau = np.mean(msd[n_steps // 2:])
print(f"kappa = {kappa:g}: simulated plateau = {plateau:.3f}, theory kT/kappa = {kT / kappa:.3f}")

# Plot simulation against theory
plt.plot(t, msd, label='Simulated MSD')
plt.plot(t, (kT / kappa) * (1 - np.exp(-2 * t / tau)), '--', label=r'Theory: $(kT/\kappa)(1-e^{-2t/\tau})$')
plt.plot(t, 2 * D * t, ':', label='Free bead: 2Dt')
plt.axhline(kT / kappa, color='gray', linewidth=0.8, label=r'Equipartition: $kT/\kappa$')
plt.ylim(0, 2 * kT / kappa)
plt.xlabel('Time')
plt.ylabel('Mean squared displacement (MSD)')
plt.title(f'MSD of {n_beads} beads in a harmonic trap ($\\kappa$ = {kappa:g})')
plt.legend()
plt.grid()
plt.savefig(f'trap_msd_kappa{kappa:g}.png')  # save before show, or the saved image is blank
plt.show()