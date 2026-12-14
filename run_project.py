"""Run the Stage 1 model, then the Stage 2 and Stage 3 allocation experiments."""


from src.experiments import run_experiments
from src.model import run_model




if __name__ == "__main__":
    frame = run_model()
    run_experiments(frame)


