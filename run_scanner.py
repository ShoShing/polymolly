"""Background scanner entrypoint. Run in a separate terminal:  python run_scanner.py"""
from src.scheduler import run_forever

if __name__ == "__main__":
    run_forever()
