''' 
Imagine a bead in the water, moving randomly because it bumps with water molecules.
We can't predict which way it moves.
This is Brownian motion, and the path it takes is called a random walk.
This code tracks where the bead is (its position x) as time passes, 
adds a random kick at every tick of the clock and plots the path it takes.
So, at every tick: new position = old position + random kick 
 - sqrt(2 * D * dt) is how strong the kick is
 - D is how jumpy the bead is (diffusion coefficient), warmer water and smaller beads have bigger D

 new position = old position + √(2·D·dt) × (random number)

This is Euler–Maruyama method: Euler + randomness
- Euler(normal, no noise): new value = old value + (rate of change) × dt
- Maruyama(random, with noise): new value = old value + (force part) × dt + (random part) × √dt

Result: with the same random kicks, D = 4 gives a path exactly 2x larger than D = 1, 
because the kick size scales with √D.
'''

import numpy as np
import matplotlib.pyplot as plt
 
dt = 0.01  # time step

# Return the bead's position at each time step for a 1D random walk
def random_walk_1d(num_steps, D):
    # Initialize position array
    positions = np.zeros(num_steps)
    kick_size = np.sqrt(2 * D * dt)
    
    # Perform random walk
    for i in range(1, num_steps):
        step = np.random.normal() 
        positions[i] = positions[i - 1] + step * kick_size  # Update position
    
    return positions


if __name__ == "__main__":
    np.random.seed(0)
    x1 = random_walk_1d(1000, D=1.0)
    np.random.seed(0)
    x4 = random_walk_1d(1000, D=4.0)
    t = np.arange(1000) * dt
    plt.plot(t, x1, label='D=1.0')
    plt.plot(t, x4, label='D=4.0')
    plt.legend()
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.title('1D Random Walk (Brownian Motion)')
    plt.grid()
    plt.show()  
