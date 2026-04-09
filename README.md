# Flappy Bird + NEAT AI — Complete Guide

---

## What you're building

A Flappy Bird game where 20 birds fly at the same time, each controlled by
its own tiny neural network. Birds that survive longer "win" and pass their
network to the next generation with small mutations. Over ~10-20 generations
the birds learn to play perfectly — without you writing a single rule about
when to jump.

This is called **Neuroevolution of Augmenting Topologies (NEAT)**.

---

## Project structure

```
flappy_neat/
├── flappy_neat.py     ← main game + AI logic
├── config-neat.txt    ← NEAT hyperparameters
└── README.md          ← this file
```

---

## Step 1 — Install Python

Download Python 3.10 or newer from https://python.org
During install, tick "Add Python to PATH".

Verify it works:
```
python --version
```

---

## Step 2 — Install the two libraries you need

Open a terminal (Command Prompt on Windows, Terminal on Mac/Linux) and run:

```bash
pip install pygame neat-python
```

- **pygame**     → draws the game window, handles keyboard input
- **neat-python** → the NEAT algorithm (handles evolution, genomes, species)

---

## Step 3 — Run the project

```bash
cd flappy_neat
python flappy_neat.py
```

A window opens. You'll see 20 birds all flying at once.
The terminal prints stats for each generation.

Controls:
  F     →  fast mode (hides graphics, trains 5x faster)
  Q     →  quit

---

## Step 4 — Watch it learn

Generation 1:  Most birds crash immediately into the first pipe.
Generation 3:  A few birds start clearing one or two pipes.
Generation 10: Most birds are clearing many pipes reliably.
Generation 20: Birds often play forever (perfect play).

---

## How NEAT works — plain English

### The neural network (each bird's brain)

Each bird has a neural network that takes 5 numbers as input and outputs
one number (should I jump?).

```
Inputs                         Output
──────                         ──────
bird_y       ─┐
velocity      ├─→  [hidden]  ─→  jump probability
dx_to_pipe    ├─→  nodes     
gap_top_dist  ┤
gap_bot_dist  ┘
```

If output > 0.5  →  jump
If output ≤ 0.5  →  do nothing

### Fitness (how do we score each bird?)

Every frame a bird survives:  +0.1 points
Every pipe it clears:         +5.0 points
Hitting a pipe or ground:     -1.0 points

Birds with higher fitness are more likely to reproduce.

### Evolution (how birds get better each generation)

1. All 20 birds fly until they all die
2. NEAT ranks them by fitness score
3. Top birds survive ("elitism")
4. Rest are created by copying a top bird's network + random mutations:
   - Weights nudged slightly (most common)
   - New connection added (sometimes)
   - New hidden node added (rarely)
5. Repeat

### Speciation (why NEAT is special)

Regular evolution kills off new mutations immediately if they score low.
NEAT groups similar networks into "species" and only competes birds within
the same species. This protects new innovations while they're still learning,
which is why NEAT evolves more complex brains over time.

---

## Key parts of the code explained

### flappy_neat.py

```python
class Bird:
    def think(self, net, pipe_x, pipe_top, pipe_bot):
        # Normalizes inputs to roughly -1 to 1
        # Feeds them into the neural network
        # Jumps if output > 0.5
```

```python
def eval_genomes(genomes, config):
    # NEAT calls this every generation
    # We create one Bird per genome
    # Simulate them all, update genome.fitness
    # NEAT uses fitness to decide who reproduces
```

### config-neat.txt

Key settings you can tweak:

| Setting            | Default | Effect                              |
|--------------------|---------|-------------------------------------|
| pop_size           | 20      | Birds per generation                |
| fitness_threshold  | 1000    | Stop when a bird reaches this score |
| weight_mutate_rate | 0.8     | How often weights change            |
| node_add_prob      | 0.2     | Chance of adding a hidden neuron    |
| conn_add_prob      | 0.5     | Chance of adding a connection       |
| elitism            | 2       | Top N always survive unchanged      |

---

## Things to try next

1. **Change pipe gap** — make it harder by reducing PIPE_GAP in flappy_neat.py
2. **More birds** — increase pop_size in config for faster evolution
3. **Save the winner** — add `pickle.dump(winner, open("best_bird.pkl","wb"))`
4. **Visualize the network** — use `neat.visualize` to draw the neural net
5. **Add a second game** — try the same NEAT approach on Snake or Pong

---

## Concepts you've learned

- Neural networks (inputs → hidden → output)
- Fitness functions (how to score an agent)
- Genetic algorithms (selection, mutation, reproduction)
- Speciation (protecting innovation)
- NEAT (topology evolves, not just weights)

These are real techniques used in robotics, game AI, and optimization.
