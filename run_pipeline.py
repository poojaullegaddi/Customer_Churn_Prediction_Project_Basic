"""Run the complete reproducible workflow from the project root."""
import subprocess
import sys

steps = [
    [sys.executable, "-m", "src.generate_data"],
    [sys.executable, "-m", "src.train"],
    [sys.executable, "-m", "src.evaluate"],
]
for command in steps:
    print("\n>>>", " ".join(command), flush=True)
    subprocess.run(command, check=True)
print("\nPipeline completed successfully.")
