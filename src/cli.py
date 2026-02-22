import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from .config import DEFAULT_TEMPERATURE, MODEL_NAME
from .controller import Controller


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen Autothinker — autonomous local LLM agent"
    )
    parser.add_argument("--hours", type=float, default=1.0,
                        help="How long to run (default: 1 hour)")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE,
                        help="Model temperature (default: 0.7)")
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        help=f"Ollama model name (default: {MODEL_NAME})")
    parser.add_argument("--seed", type=str, default="",
                        help="Starting topic/seed for the agent (default: agent picks its own)")
    args = parser.parse_args()

    ctrl = Controller(temperature=args.temp, model=args.model, seed=args.seed)
    duration = args.hours * 3600

    print(f"Starting — model={args.model} hours={args.hours} temp={args.temp} seed='{args.seed}'")
    try:
        ctrl.run_loop(duration)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        ctrl.close()
        print("\nShut down cleanly.")
        print("\nOutput files for this run:")
        print(f"  Log:      {ctrl.file_handler.baseFilename}")
        print(f"  Response: {ctrl._resp_file}")


if __name__ == "__main__":
    main()
