"""Pygame policy laboratory for the food-allocation project."""


import sys


import pygame


from data_ml import analyze_models
from simulation import (
    AllocationWorld,
    QAllocator,
    allocate_equal,
    allocate_proportional,
    select_counties,
)




WIDTH, HEIGHT = 1280, 780
BACKGROUND = (18, 24, 34)
PANEL = (32, 42, 56)
TEXT = (236, 240, 245)
MUTED = (168, 180, 194)
GREEN = (77, 201, 140)
RED = (226, 96, 96)
BLUE = (76, 148, 255)
YELLOW = (245, 190, 75)




POLICY_HELP = {
    "Equal": "Same amount to every county until demand is filled.",
    "Need proportional": "Larger current demand gets a larger share.",
    "RL total served": "Learns to serve as many units as possible.",
    "RL equity": "Learns to shrink the worst county's shortfall.",
}




def train_agents(world):
    total_agent = QAllocator(
        world.base_demands, world.supply, reward_mode="total", seed=10
    )
    equity_agent = QAllocator(
        world.base_demands, world.supply, reward_mode="equity", seed=20
    )
    total_agent.train()
    equity_agent.train()
    return total_agent, equity_agent




def make_policies(total_agent, equity_agent):
    return {
        "Equal": lambda demands, supply: allocate_equal(demands, supply),
        "Need proportional": lambda demands, supply: allocate_proportional(
            demands, supply
        ),
        "RL total served": lambda demands, supply: total_agent.allocate(demands),
        "RL equity": lambda demands, supply: equity_agent.allocate(demands),
    }




def draw_text(screen, font, text, x, y, color=TEXT):
    screen.blit(font.render(str(text), True, color), (x, y))




def main():
    analysis = analyze_models()
    selected = select_counties(analysis.data, count=8)
    world = AllocationWorld(selected)


    print(analysis.report)
    print("Training two small Q-learning agents...")
    total_agent, equity_agent = train_agents(world)
    policies = make_policies(total_agent, equity_agent)
    policy_names = list(policies)
    selected_policy = "Equal"


    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NC Food Allocation Policy Lab")
    clock = pygame.time.Clock()


    title_font = pygame.font.SysFont("arial", 28, bold=True)
    font = pygame.font.SysFont("arial", 18)
    small = pygame.font.SysFont("arial", 15)


    results = world.step(policies[selected_policy])
    running = True


    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    results = world.step(policies[selected_policy])
                elif event.key == pygame.K_r:
                    world = AllocationWorld(selected)
                    results = world.step(policies[selected_policy])
                elif pygame.K_1 <= event.key <= pygame.K_4:
                    selected_policy = policy_names[event.key - pygame.K_1]


        screen.fill(BACKGROUND)
        draw_text(screen, title_font, "North Carolina Food Allocation Policy Lab", 24, 16)
        draw_text(
            screen,
            small,
            "1-4 policy   SPACE next day   R reset   ESC quit",
            26,
            50,
            MUTED,
        )


        pygame.draw.rect(screen, PANEL, (20, 78, WIDTH - 40, 78), border_radius=8)
        draw_text(screen, font, f"ML model: {analysis.chosen_model}", 36, 90)
        draw_text(
            screen,
            font,
            f"Day {world.day}    Daily supply {world.supply:.0f} units",
            36,
            118,
        )
        source = (
            "WARNING: synthetic fallback data"
            if analysis.used_demo_data
            else "Data: 2025 County Health Rankings"
        )
        draw_text(
            screen,
            font,
            source,
            620,
            90,
            YELLOW if analysis.used_demo_data else GREEN,
        )
        draw_text(screen, small, POLICY_HELP[selected_policy], 620, 120, MUTED)


        for index, name in enumerate(policy_names):
            rect = pygame.Rect(20 + index * 312, 172, 300, 40)
            pygame.draw.rect(
                screen,
                BLUE if name == selected_policy else PANEL,
                rect,
                border_radius=6,
            )
            draw_text(screen, small, f"{index + 1}. {name}", rect.x + 12, rect.y + 11)


        # Column headers
        header_y = 230
        draw_text(screen, small, "County", 28, header_y, MUTED)
        draw_text(screen, small, "ML need", 150, header_y, MUTED)
        draw_text(screen, small, "Green = served    Red = unmet demand", 280, header_y, MUTED)
        draw_text(screen, small, "Demand", 760, header_y, MUTED)
        draw_text(screen, small, "Served", 860, header_y, MUTED)
        draw_text(screen, small, "Shortfall", 960, header_y, MUTED)


        max_demand = max(row["demand"] for row in results)
        for index, row in enumerate(results):
            y = 262 + index * 56
            name = row["county"].replace(" County", "")[:14]
            draw_text(screen, font, name, 28, y)
            draw_text(screen, small, f"{row['predicted_need']:.1f}%", 150, y + 3, MUTED)


            bar_x, bar_w = 250, 480
            demand_w = int(bar_w * row["demand"] / max_demand)
            served_w = int(bar_w * row["served"] / max_demand)
            pygame.draw.rect(screen, RED, (bar_x, y + 2, demand_w, 22), border_radius=4)
            pygame.draw.rect(screen, GREEN, (bar_x, y + 2, served_w, 22), border_radius=4)


            draw_text(screen, small, f"{row['demand']:.1f}", 760, y + 3)
            draw_text(screen, small, f"{row['served']:.1f}", 860, y + 3)
            color = RED if row["shortfall_rate"] > 0.45 else TEXT
            draw_text(screen, small, f"{row['shortfall_rate']:.0%}", 960, y + 3, color)


        total_demand = sum(row["demand"] for row in results)
        total_served = sum(row["served"] for row in results)
        worst = max(results, key=lambda row: row["shortfall_rate"])
        pygame.draw.rect(screen, PANEL, (20, 720, WIDTH - 40, 44), border_radius=8)
        draw_text(
            screen,
            font,
            f"Served {total_served:.1f} of {total_demand:.1f}    "
            f"Worst county: {worst['county'].replace(' County', '')} "
            f"at {worst['shortfall_rate']:.0%} short",
            36,
            732,
        )


        pygame.display.flip()
        clock.tick(60)


    pygame.quit()
    sys.exit()




if __name__ == "__main__":
    main()


