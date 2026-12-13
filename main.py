"""Pygame policy laboratory for the food-allocation project."""

import sys

import numpy as np
import pygame

from data_ml import analyze_models
from simulation import (
    AllocationWorld,
    QAllocator,
    allocate_equal,
    allocate_proportional,
    select_counties,
)


WIDTH, HEIGHT = 1150, 760
BACKGROUND = (21, 28, 38)
PANEL = (34, 44, 58)
TEXT = (235, 239, 244)
MUTED = (165, 177, 191)
GREEN = (77, 201, 140)
RED = (235, 91, 91)
BLUE = (76, 148, 255)
YELLOW = (245, 190, 75)


def train_agents(world):
    total_agent = QAllocator(
        world.base_demands,
        world.supply,
        reward_mode="total",
        seed=10,
    )
    equity_agent = QAllocator(
        world.base_demands,
        world.supply,
        reward_mode="equity",
        seed=20,
    )

    total_agent.train()
    equity_agent.train()
    return total_agent, equity_agent


def make_policies(total_agent, equity_agent):
    return {
        "Equal": lambda demands, supply: allocate_equal(demands, supply),
        "Need proportional": (
            lambda demands, supply: allocate_proportional(demands, supply)
        ),
        "RL total served": (
            lambda demands, supply: total_agent.allocate(demands)
        ),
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

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NC Food Allocation Policy Lab")
    clock = pygame.time.Clock()

    title_font = pygame.font.SysFont("arial", 28, bold=True)
    normal_font = pygame.font.SysFont("arial", 18)
    small_font = pygame.font.SysFont("arial", 14)

    selected_policy = "Equal"
    policy_names = list(policies)
    results = world.step(policies[selected_policy])

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    results = world.step(policies[selected_policy])
                elif event.key == pygame.K_r:
                    world = AllocationWorld(selected)
                    results = world.step(policies[selected_policy])
                elif pygame.K_1 <= event.key <= pygame.K_4:
                    index = event.key - pygame.K_1
                    selected_policy = policy_names[index]

        screen.fill(BACKGROUND)

        draw_text(
            screen,
            title_font,
            "North Carolina Food Allocation Policy Lab",
            28,
            20,
        )
        draw_text(
            screen,
            small_font,
            "1–4 select policy | SPACE advances one day | R resets | ESC exits",
            30,
            58,
            MUTED,
        )

        pygame.draw.rect(screen, PANEL, (25, 88, 1100, 92), border_radius=8)
        draw_text(
            screen,
            normal_font,
            f"ML model: {analysis.chosen_model}",
            42,
            100,
        )
        draw_text(
            screen,
            normal_font,
            f"Day: {world.day}   Daily supply: {world.supply:.0f} units",
            42,
            130,
        )

        if analysis.used_demo_data:
            draw_text(
                screen,
                normal_font,
                "WARNING: Synthetic fallback data is active",
                620,
                100,
                YELLOW,
            )
        else:
            draw_text(
                screen,
                normal_font,
                "Data: 2025 County Health Rankings",
                620,
                100,
                GREEN,
            )

        x = 30
        for index, name in enumerate(policy_names):
            color = BLUE if name == selected_policy else PANEL
            rect = pygame.Rect(x, 195, 255, 42)
            pygame.draw.rect(screen, color, rect, border_radius=6)
            draw_text(
                screen,
                small_font,
                f"{index + 1}. {name}",
                x + 12,
                208,
            )
            x += 270

        draw_text(
            screen,
            normal_font,
            f"Selected policy: {selected_policy}",
            30,
            252,
            BLUE,
        )

        max_demand = max(row["demand"] for row in results)
        start_y = 292

        for index, row in enumerate(results):
            y = start_y + index * 52
            name = row["county"].replace(" County", "")[:16]

            draw_text(screen, small_font, name, 30, y)
            draw_text(
                screen,
                small_font,
                f"ML need: {row['predicted_need']:.1f}%",
                155,
                y,
                MUTED,
            )

            bar_x = 305
            bar_width = 610
            demand_width = int(bar_width * row["demand"] / max_demand)
            served_width = int(bar_width * row["served"] / max_demand)

            pygame.draw.rect(
                screen,
                RED,
                (bar_x, y, demand_width, 18),
                border_radius=4,
            )
            pygame.draw.rect(
                screen,
                GREEN,
                (bar_x, y, served_width, 18),
                border_radius=4,
            )

            draw_text(
                screen,
                small_font,
                f"Demand {row['demand']:.1f} | "
                f"Served {row['served']:.1f} | "
                f"Shortfall {row['shortfall_rate']:.0%}",
                930,
                y,
            )

        total_demand = sum(row["demand"] for row in results)
        total_served = sum(row["served"] for row in results)
        worst = max(row["shortfall_rate"] for row in results)

        draw_text(
            screen,
            normal_font,
            f"Total served: {total_served:.1f}/{total_demand:.1f}   "
            f"Worst county shortfall: {worst:.0%}",
            30,
            718,
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()

