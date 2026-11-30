"""
Here we release 1000 beads instead of just one, and track their positions over time.
We can then calculate the mean squared displacement (MSD) of the beads, which is a
measure of how far they have moved from their starting positions on average.
The MSD is calculated as the average of the squared distances of each bead from its initial position.
(Why squared? because the positions can be either right(+) or left(-), plain average would give 0)
MSD(t) = average of x² over all beads
kick = k × ξ, where k = √(2·D·dt) and ξ = random number 
average of x² = average of (k × ξ)² = k² × average of ξ² = k² × 1 = 2·D·dt
So, MSD(t) = 2·D·dt × number of steps = 2·D·t
This is a linear relationship between MSD and time, which is a hallmark of Brownian motion.
We can plot MSD vs time to visualize this relationship.


Result: with 1,000 beads and D = 1, the simulated MSD follows 2Dt closely
and reaches about 20 at t = 10.
"""

import numpy as np
import matplotlib.pyplot as plt
from random_walk import random_walk_1d, dt

n_beads = 1000
n_steps = 1000
D = 1.0

x = np.zeros((n_beads, n_steps))
for i in range(n_beads):
    x[i] = random_walk_1d(n_steps, D)

msd = np.mean(x**2, axis=0)  # Calculate MSD for each time step
t = np.arange(n_steps) * dt  # Time array

plt.plot(t, msd, label='Simulated MSD')
plt.plot(t, 2 * D * t, '--', label='Theory: 2Dt')
plt.xlabel('Time')
plt.ylabel('Mean Squared Displacement (MSD)')
plt.title('Mean Squared Displacement of 1000 Beads in 1D Random Walk')
plt.legend()
plt.grid()
plt.show()



