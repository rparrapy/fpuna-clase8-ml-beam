import json
from pathlib import Path

from beam_ml_streaming.synthetic import generate_events

output = Path("tmp/events.jsonl")
output.parent.mkdir(exist_ok=True)
output.write_text("\n".join(json.dumps(row) for row in generate_events(80, seed=88)) + "\n")
print(output)
