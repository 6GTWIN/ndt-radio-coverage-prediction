"""Extract the RSRP samples from the OAI gNB logs.

Reads data/logs/<i>.log for each measurement location i and writes the RSRP
samples (dBm, one per line) to data/rsrp_values/RSRP_<i>.txt.
"""
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
LOG_DIR = DATA_DIR / "logs"
OUTPUT_DIR = DATA_DIR / "rsrp_values"
N_LOCATIONS = 17

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for i in range(1, N_LOCATIONS + 1):
    log_file = LOG_DIR / f"{i}.log"
    if not log_file.exists():
        print(f"File {log_file} not found.")
        continue

    # Matches entries such as "RSRP -117 dBm"
    rsrp_values = re.findall(r"RSRP\s+(-?\d+)\s*dBm", log_file.read_text())
    if not rsrp_values:
        print(f"No RSRP values found in {log_file}")
        continue

    output_file = OUTPUT_DIR / f"RSRP_{i}.txt"
    output_file.write_text("\n".join(rsrp_values) + "\n")
    print(f"{log_file.name}: {len(rsrp_values)} samples -> {output_file.name}")
