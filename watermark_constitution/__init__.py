"""Constitution-guided watermarking: offline configuration search and constrained deployment."""


def load_constitution(path):
    from watermark_constitution.constitution import (
        compile_constitution,
        load_provider_constitution,
    )

    return compile_constitution(load_provider_constitution(path))


__all__ = ["load_constitution"]
