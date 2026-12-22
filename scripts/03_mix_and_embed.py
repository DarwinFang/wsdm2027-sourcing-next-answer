"""Build the Mixed pools and embed all questions and answers with multilingual-e5-base."""
import _path  # noqa: F401
from sourcing import embed, generate

if __name__ == '__main__':
    for mode in ['independent', 'list']:
        generate.mix(mode)
    embed.encode()
