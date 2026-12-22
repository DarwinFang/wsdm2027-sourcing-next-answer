"""Rate human and Mixed List answers (needs OPENAI_API_KEY) and recompute the exchange ratio without low-rated answers."""
import argparse

import _path  # noqa: F401
from sourcing import quality

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-rating', action='store_true')
    a = ap.parse_args()
    if not a.skip_rating:
        quality.rate()
    for row in quality.filtered_ratio():
        print(row)
