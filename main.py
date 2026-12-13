from src.preprocessing import run_preprocessing
from src.eda import run_eda
from src.modeling import run_modeling


def main():
    run_preprocessing()
    run_eda()
    run_modeling()
    print("\nPipeline finished. Outputs saved to data/processed/ and outputs/figures/.")

if __name__ == "__main__":
    main()
