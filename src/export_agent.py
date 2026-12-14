"""Train one utilitarian agent and one maximin agent, then save their Q-tables."""


import pickle
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


import numpy as np


from src.experiments import train_agent
from src.interactive import load_counties, supply_settings
from src.model import run_model




def main():
    frame = run_model()
    counties = load_counties(frame)
    capacity, _ = supply_settings(counties)
    trucks = 12
    saved = {
        "counties": [county["county"] for county in counties],
        "trucks_trained": trucks,
        "capacity": capacity,
        "episodes": 800,
    }
    for mode in ("utilitarian", "maximin"):
        print(f"Training {mode} agent...")
        agent, _ = train_agent(counties, trucks, capacity, mode, seed=0)
        saved[mode] = {tuple(state): values.tolist() for state, values in agent.q.items()}
        print(f"  States visited: {len(saved[mode])}")


    path = ROOT / "results" / "q_tables.pkl"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(saved))
    print(f"Saved {path}")




if __name__ == "__main__":
    main()


