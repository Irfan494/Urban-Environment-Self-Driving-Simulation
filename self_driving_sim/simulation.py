import pygame
import math
import random

pygame.init()

# ---------- SETTINGS ----------
WIDTH, HEIGHT = 1000, 700
FPS = 60
TRACK_WIDTH = 180
NUM_NPC = 5
MAX_SPEED = 5
MIN_SPEED = 2

# Colors
WHITE = (255, 255, 255)
GREY = (80, 80, 80)
GREEN = (30, 150, 30)
YELLOW = (255, 255, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 255)

# Screen
WIN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pro Self-Driving Car Simulation")
clock = pygame.time.Clock()

# ---------- UTILITIES ----------
def load_car(color, scale=(40,20)):
    surf = pygame.Surface(scale, pygame.SRCALPHA)
    pygame.draw.rect(surf, color, (0, 0, scale[0], scale[1]), border_radius=4)
    return surf

def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def bezier(t, points):
    n = len(points) - 1
    x = y = 0
    for i, (px, py) in enumerate(points):
        binom = math.comb(n, i)
        x += binom * ((1-t)**(n-i)) * (t**i) * px
        y += binom * ((1-t)**(n-i)) * (t**i) * py
    return x, y

def angle_between(p1, p2):
    return math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))

# ---------- CLASSES ----------
class Track:
    def __init__(self):
        self.segments = [
            [(200,600),(300,500),(500,500),(600,400)],
            [(600,400),(700,300),(800,300),(850,200)],
            [(850,200),(750,400),(650,500),(500,600)],
            [(500,600),(400,700),(300,700),(200,600)]
        ]
        self.points = self.generate_points()

    def generate_points(self, steps_per_seg=200):
        pts = []
        for seg in self.segments:
            for i in range(steps_per_seg):
                t = i/steps_per_seg
                pts.append(bezier(t, seg))
        return pts

    def draw(self, win):
        # Draw road
        for i in range(len(self.points)-1):
            pygame.draw.line(win, GREY, self.points[i], self.points[i+1], TRACK_WIDTH)
        # Draw centerline
        for i in range(0,len(self.points)-1,5):
            pygame.draw.line(win, YELLOW, self.points[i], self.points[i+1], 2)
        # Side borders
        for i in range(0,len(self.points)-1,5):
            pygame.draw.line(win, WHITE, (self.points[i][0]-TRACK_WIDTH//2,self.points[i][1]-TRACK_WIDTH//2),
                             (self.points[i+1][0]-TRACK_WIDTH//2,self.points[i+1][1]-TRACK_WIDTH//2),2)
            pygame.draw.line(win, WHITE, (self.points[i][0]+TRACK_WIDTH//2,self.points[i][1]+TRACK_WIDTH//2),
                             (self.points[i+1][0]+TRACK_WIDTH//2,self.points[i+1][1]+TRACK_WIDTH//2),2)

class Car:
    def __init__(self, track_points, color=BLUE):
        self.track = track_points
        self.index = random.randint(0,len(track_points)-1)
        self.x, self.y = self.track[self.index]
        self.width, self.height = 40, 20
        self.color = color
        self.surface = load_car(color,(self.width,self.height))
        self.speed = random.uniform(MIN_SPEED, MAX_SPEED)

    def move(self):
        self.index += int(self.speed)
        if self.index >= len(self.track):
            self.index = 0
        self.x, self.y = self.track[self.index]

    def draw(self, win):
        next_index = (self.index+1) % len(self.track)
        angle = angle_between((self.x,self.y), self.track[next_index])
        rotated = pygame.transform.rotate(self.surface, -angle)
        rect = rotated.get_rect(center=(self.x,self.y))
        win.blit(rotated, rect.topleft)

# ---------- INITIALIZATION ----------
track = Track()
agent = Car(track.points, BLUE)
npcs = [Car(track.points, RED) for _ in range(NUM_NPC)]

# ---------- MAIN LOOP ----------
running = True
while running:
    clock.tick(FPS)
    WIN.fill(GREEN)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Move cars
    agent.move()
    for npc in npcs:
        npc.move()

    # Draw track and cars
    track.draw(WIN)
    for npc in npcs:
        npc.draw(WIN)
    agent.draw(WIN)

    pygame.display.update()

pygame.quit()
