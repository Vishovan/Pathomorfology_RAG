import argparse
import json

parser = argparse.ArgumentParser(description="Validate Ki-67 cell counts.")
parser.add_argument("positive", type=int)
parser.add_argument("total", type=int)
args = parser.parse_args()
if args.total <= 0 or not 0 <= args.positive <= args.total:
    parser.error("Expected 0 <= positive <= total and total > 0.")
print(json.dumps({"positive": args.positive, "total": args.total}))
