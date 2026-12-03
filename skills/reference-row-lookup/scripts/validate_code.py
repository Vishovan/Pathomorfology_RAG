import argparse
import json
import re

parser = argparse.ArgumentParser(description="Validate an educational reference code.")
parser.add_argument("code")
code = parser.parse_args().code.strip().upper()
if re.fullmatch(r"IHC-[0-9]{3}", code) is None:
    parser.error("Expected a code like IHC-001.")
print(json.dumps({"code": code}))
