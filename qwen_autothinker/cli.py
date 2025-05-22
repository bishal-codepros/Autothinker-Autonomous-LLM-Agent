import argparse
import time
from .controller import Controller
from .config import DEFAULT_TEMPERATURE

def main():
    parser = argparse.ArgumentParser(description="Qwen Autothinker Agent")
    parser.add_argument("--hours", type=float, default=1, help="Number of hours to run the agent.")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE, help="Temperature for the Ollama model.")
    args = parser.parse_args()

    controller = Controller(temperature=args.temp)

    run_duration_seconds = args.hours * 3600
    start_time = time.time()

    print(f"Starting Qwen Autothinker for {args.hours} hours with temperature {args.temp}.")
    try:
        controller.run_loop(run_duration_seconds)
    except KeyboardInterrupt:
        print("\nUser interrupted. Shutting down...")
    finally:
        end_time = time.time()
        print(f"Agent finished. Total runtime: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()