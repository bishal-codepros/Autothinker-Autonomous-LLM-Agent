import argparse
from pymath.core import add, subtract

def main():
    parser = argparse.ArgumentParser(description="A simple command-line calculator.")
    subparsers = parser.add_subparsers(dest="command")

    parser_add = subparsers.add_parser("add", help="Add two numbers.")
    parser_add.add_argument("a", type=int, help="The first number.")
    parser_add.add_argument("b", type=int, help="The second number.")

    parser_subtract = subparsers.add_parser("subtract", help="Subtract two numbers.")
    parser_subtract.add_argument("a", type=int, help="The first number.")
    parser_subtract.add_argument("b", type=int, help="The second number.")

    args = parser.parse_args()

    if args.command == "add":
        result = add(args.a, args.b)
        print(f"The result is: {result}")
    elif args.command == "subtract":
        result = subtract(args.a, args.b)
        print(f"The result is: {result}")

if __name__ == "__main__":
    main()
