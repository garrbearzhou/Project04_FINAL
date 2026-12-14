"""Geographic policy lab for all 100 North Carolina counties."""


import sys


import numpy as np
import pygame


from data_ml import analyze_models
from routing import HUBS
from simulation import (
    LinearAllocator,
    World,
    policy_equal,
    policy_logistics,
    policy_proportional,
)


WIDTH, HEIGHT = 1480, 820
BG, PANEL = (14, 20, 30), (24, 33, 46)
TEXT, MUTED = (236, 240, 245), (168, 180, 194)
GREEN, AMBER, RED, BLUE = (78, 196, 136), (232, 186, 74), (226, 96, 96), (90, 154, 255)


HELP = {
    "Equal": "Every county gets the same amount. Large counties are left short.",
    "Proportional": "Food follows demand. Shortfall rates stay close together.",
    "A* cost-aware": "Food follows demand divided by A* miles. Distant counties lose.",
    "Learned meals": "Searches for a rule that limits miles without abandoning a county.",
    "Learned equity": "Searches for a rule that reduces the worst county's shortfall.",
}




def learned_policy(agent, world):
    carry = np.array([c.carryover for c in world.counties])
    rural = np.array([c.rural for c in world.counties])
    return lambda demand, supply, costs: agent.allocate(
        demand, supply, costs, carry, rural
    )




def projector(network):
    points = list(network.nodes.values())
    min_lon, max_lon = min(p[0] for p in points), max(p[0] for p in points)
    min_lat, max_lat = min(p[1] for p in points), max(p[1] for p in points)
    width_miles = (max_lon - min_lon) * 55.0
    height_miles = (max_lat - min_lat) * 69.0
    scale = min(940 / width_miles, 560 / height_miles)


    def project(lon, lat):
        x = 36 + (lon - min_lon) * 55.0 * scale
        y = 150 + (max_lat - lat) * 69.0 * scale
        return int(x), int(y)


    return project




def color_for(shortfall: float):
    if shortfall < 0.35:
        return GREEN
    if shortfall < 0.6:
        return AMBER
    return RED




def text(screen, font, msg, x, y, color=TEXT):
    screen.blit(font.render(str(msg), True, color), (x, y))




def main():
    analysis = analyze_models()
    if analysis.used_demo_data:
        raise SystemExit("Real county data is required for the final demo.")
    world = World(analysis.data)
    print(analysis.report)
    print("Searching allocation policies...")
    base = np.array([
        max(1.0, c.population * c.predicted / 1000.0) for c in world.counties
    ])
    rural = np.array([c.rural for c in world.counties])
    meals_agent, equity_agent = LinearAllocator("meals", 10), LinearAllocator("equity", 20)
    meals_agent.train(base, world.costs, rural, world.supply)
    equity_agent.train(base, world.costs, rural, world.supply)


    names = ["Equal", "Proportional", "A* cost-aware", "Learned meals", "Learned equity"]
    current = "Proportional"
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("North Carolina food allocation")
    clock = pygame.time.Clock()
    title = pygame.font.SysFont("arial", 28, bold=True)
    body = pygame.font.SysFont("arial", 18)
    small = pygame.font.SysFont("arial", 15)
    project = projector(world.network)


    def policy():
        return {
            "Equal": policy_equal,
            "Proportional": policy_proportional,
            "A* cost-aware": policy_logistics,
            "Learned meals": learned_policy(meals_agent, world),
            "Learned equity": learned_policy(equity_agent, world),
        }[current]


    rows = world.step(policy())
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    rows = world.step(policy())
                elif event.key == pygame.K_c:
                    world.eastern_closure = not world.eastern_closure
                    rows = world.step(policy())
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    current = names[event.key - pygame.K_1]
                    rows = world.step(policy())


        screen.fill(BG)
        text(screen, title, "Where should limited food go?", 28, 16)
        text(screen, small, "1–5 policy     SPACE next day     C eastern road closure     ESC quit", 30, 52, MUTED)
        text(screen, body, HELP[current], 30, 78, BLUE)


        for i, name in enumerate(names):
            rect = pygame.Rect(28 + i * 196, 108, 186, 32)
            pygame.draw.rect(screen, BLUE if name == current else PANEL, rect, border_radius=6)
            text(screen, small, f"{i + 1}  {name}", rect.x + 10, rect.y + 8)


        # Neighbor lines sketch the state. Delivery lines are drawn only for the worst counties.
        by_name = {row["county"]: row for row in rows}
        for row in rows:
            here = project(row["lon"], row["lat"])
            neighbors = sorted(
                rows,
                key=lambda other: (other["lon"] - row["lon"]) ** 2 + (other["lat"] - row["lat"]) ** 2,
            )[1:3]
            for other in neighbors:
                pygame.draw.line(screen, (38, 50, 66), here, project(other["lon"], other["lat"]), 1)


        if world.eastern_closure:
            band_x = project(-78.2, rows[0]["lat"])[0]
            pygame.draw.rect(screen, (80, 30, 30), (band_x, 150, 980 - band_x, 560), 1)
            text(screen, small, "Eastern roads penalized", band_x + 8, 156, RED)


        worst = sorted(rows, key=lambda r: r["shortfall_rate"], reverse=True)[:8]
        for row in worst:
            start = project(*HUBS[row["hub"]])
            end = project(row["lon"], row["lat"])
            pygame.draw.line(screen, (150, 170, 205), start, end, 1)


        for row in rows:
            radius = 3 + int(4 * np.sqrt(row["population"] / max(r["population"] for r in rows)))
            pygame.draw.circle(screen, color_for(row["shortfall_rate"]), project(row["lon"], row["lat"]), radius)


        for name, coord in HUBS.items():
            px = project(*coord)
            pygame.draw.rect(screen, (190, 150, 255), (px[0] - 5, px[1] - 5, 10, 10))
            text(screen, small, name, px[0] + 8, px[1] - 16, (214, 186, 255))


        panel = pygame.Rect(1040, 160, 410, 620)
        pygame.draw.rect(screen, PANEL, panel, border_radius=10)
        served = sum(r["served"] for r in rows)
        demand = sum(r["demand"] for r in rows)
        miles = sum(r["miles"] * r["served"] for r in rows)
        worst_row = max(rows, key=lambda r: r["shortfall_rate"])
        rural_short = np.mean([r["shortfall_rate"] for r in rows if r["rural"] >= 50])
        urban_short = np.mean([r["shortfall_rate"] for r in rows if r["rural"] < 50])
        closure = "ON" if world.eastern_closure else "OFF"
        lines = [
            f"Day {world.day}     Closure: {closure}",
            f"Meals served     {served:,.0f}",
            f"Demand           {demand:,.0f}",
            f"Supply used      {served / world.supply:.0%}",
            f"Meal-miles       {miles / 1_000_000:.2f} million",
            f"Worst county     {worst_row['county']} {worst_row['shortfall_rate']:.0%}",
            f"Rural shortfall  {rural_short:.0%}",
            f"Urban shortfall  {urban_short:.0%}",
        ]
        for i, line in enumerate(lines):
            text(screen, body, line, 1064, 184 + i * 30)


        text(screen, small, "Green under 35%    Amber 35–60%    Red over 60%", 1064, 440, MUTED)
        text(screen, body, "Counties left shortest", 1064, 472)
        for i, row in enumerate(worst):
            y = 508 + i * 30
            text(
                screen,
                small,
                f"{row['county'][:14]:14} {row['shortfall_rate']:.0%}   {row['miles']:.0f} mi via {row['hub']}",
                1064,
                y,
            )


        pygame.display.flip()
        clock.tick(30)


    pygame.quit()
    sys.exit()




if __name__ == "__main__":
    main()


