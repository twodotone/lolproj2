import sys
import os
from backtest import run_backtest

def main():
    leagues = ["NLC"]
    original_stdout = sys.stdout
    
    for league in leagues:
        output_file = f"backtest_output_{league.lower()}.txt"
        print(f"Running backtest for {league} -> {output_file}...", file=original_stdout)
        
        with open(output_file, "w", encoding="utf-8") as f:
            sys.stdout = f
            try:
                run_backtest(league)
            except Exception as e:
                import traceback
                traceback.print_exc()
            finally:
                sys.stdout = original_stdout
                print(f"Finished {league}.", file=original_stdout)

if __name__ == "__main__":
    main()
