"""
Flappy Bird + NEAT AI
=====================
How it works:
  - 20 birds fly simultaneously, each with their own neural network brain
  - Birds that fly further get higher "fitness" scores
  - After all birds die, the best ones reproduce with small mutations
  - Over generations, the birds evolve to get better and better
  - No hand-coded rules — the AI figures it out on its own!

Controls:
  SPACE / Q  →  Quit
  F          →  Toggle fast mode (skip rendering to train faster)
"""

import pygame
import neat
import os
import sys
import random

# ── Window settings ──────────────────────────────────────────────────────────
WIN_W, WIN_H = 500, 700
FPS = 30

# ── Colors ───────────────────────────────────────────────────────────────────
SKY       = (135, 206, 235)
WHITE     = (255, 255, 255)
GREEN     = (34, 139, 34)
DARK_GRN  = (0, 100, 0)
GROUND_C  = (210, 180, 140)
YELLOW    = (255, 215, 0)
ORANGE    = (255, 140, 0)
RED       = (220, 50, 50)
GRAY      = (180, 180, 180)
BLACK     = (0, 0, 0)
BLUE      = (70, 130, 180)

# ── Physics ───────────────────────────────────────────────────────────────────
GRAVITY     = 0.4
JUMP_VEL    = -8.5
PIPE_SPEED  = 4
PIPE_GAP    = 160
PIPE_FREQ   = 90   # frames between pipes

# ── Global state (updated by eval_genomes) ────────────────────────────────────
GEN = 0


# ─────────────────────────────────────────────────────────────────────────────
#  BIRD
# ─────────────────────────────────────────────────────────────────────────────
class Bird:
    """One bird = one neural network brain."""

    RADIUS = 14

    def __init__(self, x, y):
        self.x = x
        self.y = float(y)
        self.vel = 0          # vertical velocity
        self.alive = True
        self.score = 0        # frames survived (= fitness)
        self.ticks = 0        # animation counter

    # Called every frame with the nearest pipe info
    def think(self, net, pipe_x, pipe_top, pipe_bot):
        """
        Neural net inputs (all normalized to roughly -1 … 1):
          0: bird y position
          1: bird vertical velocity
          2: horizontal distance to next pipe
          3: distance to pipe top opening
          4: distance to pipe bottom opening
        Output > 0.5  →  jump
        """
        bird_y   = self.y / WIN_H
        vel      = self.vel / 10
        dx       = (pipe_x - self.x) / WIN_W
        gap_top  = (self.y - pipe_top) / WIN_H
        gap_bot  = (pipe_bot - self.y) / WIN_H

        output = net.activate([bird_y, vel, dx, gap_top, gap_bot])
        if output[0] > 0.5:
            self.jump()

    def jump(self):
        self.vel = JUMP_VEL

    def update(self):
        self.vel += GRAVITY
        self.vel = min(self.vel, 15)   # terminal velocity
        self.y += self.vel
        self.score += 1
        self.ticks += 1

    def draw(self, win, is_best=False):
        """Draw a simple bird shape; best bird is highlighted."""
        color  = YELLOW if is_best else ORANGE
        border = ORANGE if is_best else RED
        cx, cy = int(self.x), int(self.y)

        pygame.draw.circle(win, color, (cx, cy), self.RADIUS)
        pygame.draw.circle(win, border, (cx, cy), self.RADIUS, 2)

        # Eye
        pygame.draw.circle(win, BLACK, (cx + 6, cy - 4), 3)
        pygame.draw.circle(win, WHITE, (cx + 7, cy - 5), 1)

        # Beak (pointing right)
        beak = [(cx + self.RADIUS, cy),
                (cx + self.RADIUS + 8, cy - 3),
                (cx + self.RADIUS + 8, cy + 3)]
        pygame.draw.polygon(win, ORANGE, beak)

        # Wing flap
        flap = abs((self.ticks % 20) - 10) / 10   # 0 → 1 → 0
        wy = cy + int(flap * 6)
        wing = [(cx - 4, cy + 4), (cx - 14, wy + 8), (cx + 4, wy + 2)]
        pygame.draw.polygon(win, RED, wing)

    def get_rect(self):
        r = self.RADIUS - 3   # slightly smaller hitbox
        return pygame.Rect(self.x - r, self.y - r, r*2, r*2)


# ─────────────────────────────────────────────────────────────────────────────
#  PIPE
# ─────────────────────────────────────────────────────────────────────────────
class Pipe:
    WIDTH = 60

    def __init__(self, x):
        self.x = float(x)
        # Random gap position
        self.top    = random.randint(80, WIN_H - PIPE_GAP - 150)
        self.bottom = self.top + PIPE_GAP
        self.passed = False

    def update(self):
        self.x -= PIPE_SPEED

    def draw(self, win):
        cap_h = 18
        cap_w = self.WIDTH + 10

        # Top pipe
        pygame.draw.rect(win, GREEN, (self.x, 0, self.WIDTH, self.top))
        pygame.draw.rect(win, DARK_GRN, (self.x - 5, self.top - cap_h, cap_w, cap_h))

        # Bottom pipe
        pygame.draw.rect(win, GREEN, (self.x, self.bottom, self.WIDTH, WIN_H - self.bottom))
        pygame.draw.rect(win, DARK_GRN, (self.x - 5, self.bottom, cap_w, cap_h))

    def collides(self, bird):
        br = bird.get_rect()
        top_rect = pygame.Rect(self.x - 5, 0, self.WIDTH + 10, self.top)
        bot_rect = pygame.Rect(self.x - 5, self.bottom, self.WIDTH + 10, WIN_H)
        return br.colliderect(top_rect) or br.colliderect(bot_rect)

    def off_screen(self):
        return self.x + self.WIDTH < 0


# ─────────────────────────────────────────────────────────────────────────────
#  GROUND
# ─────────────────────────────────────────────────────────────────────────────
class Ground:
    H = 80
    Y = WIN_H - H

    def __init__(self):
        self.offset = 0

    def update(self):
        self.offset = (self.offset + PIPE_SPEED) % 40

    def draw(self, win):
        pygame.draw.rect(win, GROUND_C, (0, self.Y, WIN_W, self.H))
        pygame.draw.rect(win, (139, 90, 43), (0, self.Y, WIN_W, 6))
        # Stripe pattern
        for x in range(-self.offset, WIN_W, 40):
            pygame.draw.line(win, (170, 120, 60), (x, self.Y + 6), (x + 20, self.Y + 6), 2)

    def collides(self, bird):
        return bird.y + bird.RADIUS >= self.Y


# ─────────────────────────────────────────────────────────────────────────────
#  HUD
# ─────────────────────────────────────────────────────────────────────────────
def draw_hud(win, font, big_font, gen, alive, best_score, current_score):
    # Semi-transparent panel
    panel = pygame.Surface((220, 110), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 100))
    win.blit(panel, (10, 10))

    lines = [
        (big_font, f"Score: {current_score}", WHITE),
        (font,     f"Generation: {gen}",      YELLOW),
        (font,     f"Birds alive: {alive}",   (150, 255, 150)),
        (font,     f"Best ever:  {best_score}", GRAY),
    ]
    for i, (f, text, color) in enumerate(lines):
        surf = f.render(text, True, color)
        win.blit(surf, (18, 16 + i * 24))


def draw_background(win):
    win.fill(SKY)
    # Simple clouds
    for cx, cy in [(80, 80), (230, 50), (380, 90), (150, 130)]:
        pygame.draw.ellipse(win, WHITE, (cx, cy, 90, 35))
        pygame.draw.ellipse(win, WHITE, (cx + 25, cy - 15, 60, 30))


# ─────────────────────────────────────────────────────────────────────────────
#  NEAT EVALUATION — called every generation
# ─────────────────────────────────────────────────────────────────────────────
def eval_genomes(genomes, config):
    """
    NEAT calls this with a list of (genome_id, genome) pairs.
    We create one Bird per genome, simulate them all together,
    and assign genome.fitness = how long the bird survived.
    """
    global GEN
    GEN += 1

    pygame.init()
    win = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Flappy Bird — NEAT AI")
    clock = pygame.time.Clock()
    font     = pygame.font.SysFont("Arial", 18, bold=True)
    big_font = pygame.font.SysFont("Arial", 26, bold=True)

    # Build parallel lists: genome / network / bird
    nets, ge, birds = [], [], []
    for _, genome in genomes:
        genome.fitness = 0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        ge.append(genome)
        birds.append(Bird(80, WIN_H // 2))

    pipes  = [Pipe(WIN_W + 50)]
    ground = Ground()
    frame  = 0
    best_ever = 0
    fast_mode = False  # press F to toggle

    running = True
    while running and birds:
        clock.tick(FPS * (5 if fast_mode else 1))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_f:
                    fast_mode = not fast_mode

        frame += 1

        # Spawn new pipes
        if frame % PIPE_FREQ == 0:
            pipes.append(Pipe(WIN_W + 20))

        # Remove off-screen pipes
        pipes = [p for p in pipes if not p.off_screen()]

        # Find the next pipe each bird should target
        next_pipe = next((p for p in pipes if p.x + Pipe.WIDTH > birds[0].x - 5), pipes[0]) if pipes else None

        # Update each bird
        to_remove = []
        for i, bird in enumerate(birds):
            bird.update()

            # Let the bird's brain decide
            if next_pipe:
                bird.think(nets[i], next_pipe.x, next_pipe.top, next_pipe.bottom)

            # Reward surviving each frame
            ge[i].fitness += 0.1

            # Kill if hit ground or ceiling
            if ground.collides(bird) or bird.y < 0:
                ge[i].fitness -= 1
                to_remove.append(i)
                continue

            # Kill if hit pipe; reward for passing
            hit = False
            for pipe in pipes:
                if pipe.collides(bird):
                    ge[i].fitness -= 1
                    to_remove.append(i)
                    hit = True
                    break
                if not pipe.passed and pipe.x + Pipe.WIDTH < bird.x:
                    pipe.passed = True
                    ge[i].fitness += 5   # big reward for clearing a pipe!
            if hit:
                continue

        # Remove dead birds (reverse order to keep indices valid)
        for i in reversed(to_remove):
            birds.pop(i)
            nets.pop(i)
            ge.pop(i)

        ground.update()
        for pipe in pipes:
            pipe.update()

        # Track best score this gen
        current_best = max((b.score for b in birds), default=0)
        best_ever = max(best_ever, current_best)

        # ── Draw ──
        if not fast_mode:
            draw_background(win)
            for pipe in pipes:
                pipe.draw(win)
            ground.draw(win)

            # Draw all birds; highlight the one with highest score
            best_bird = max(birds, key=lambda b: b.score) if birds else None
            for bird in birds:
                bird.draw(win, is_best=(bird is best_bird))

            draw_hud(win, font, big_font, GEN, len(birds), best_ever, current_best)

            # Fast-mode hint
            hint = font.render("F = fast mode  |  Q = quit", True, (200, 200, 200))
            win.blit(hint, (WIN_W - hint.get_width() - 10, WIN_H - 28))

            pygame.display.flip()

    pygame.quit()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def run():
    config_path = os.path.join(os.path.dirname(__file__), "config-neat.txt")
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    population = neat.Population(config)

    # Live stats printed to terminal
    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())

    # Run up to 50 generations (stops early if fitness threshold reached)
    winner = population.run(eval_genomes, 50)
    print("\n\nBest genome:\n", winner)


if __name__ == "__main__":
    run()
