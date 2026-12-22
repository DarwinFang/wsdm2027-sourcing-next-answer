"""Build work/questions.jsonl from the downloaded datasets."""
import _path  # noqa: F401
from sourcing import datasets

if __name__ == '__main__':
    datasets.build()
