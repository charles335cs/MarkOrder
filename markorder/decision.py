"""Compare two decoders on the same reconstructed RGB image."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OrderDecision:
    """The higher bit accuracy identifies the earlier watermark."""

    accuracy_a: float
    accuracy_b: float
    order: str | None


def _missing_reference(bits):
    """Treat blank inputs as missing without testing the truth of a bit array."""
    if bits is None:
        return True
    if isinstance(bits, str):
        return not bits.strip()
    if isinstance(bits, (list, tuple)):
        return len(bits) == 0
    return getattr(bits, "shape", None) == (0,)


def _bits(bits):
    if isinstance(bits, str):
        if bits and set(bits) <= {"0", "1"}:
            return tuple(int(bit) for bit in bits)
    else:
        if hasattr(bits, "tolist"):
            bits = bits.tolist()
        if (
            isinstance(bits, (list, tuple))
            and bits
            and all(bit in (0, 1) for bit in bits)
        ):
            return tuple(int(bit) for bit in bits)
    raise ValueError(
        "Expected a nonempty 1-D binary vector or a string of zeros and ones."
    )


def _matches(decoded, reference):
    observed, expected = _bits(decoded), _bits(reference)
    if len(observed) != len(expected):
        raise ValueError("Each decoded message must match its own reference length.")
    return sum(a == b for a, b in zip(observed, expected)), len(expected)


def compare_bits(decoded_a, reference_a, decoded_b, reference_b):
    """Compare normalized bit scores exactly even if the payload lengths differ."""
    a, length_a = _matches(decoded_a, reference_a)
    b, length_b = _matches(decoded_b, reference_b)
    # Compare fractions without rounding either bit accuracy.
    difference = a * length_b - b * length_a
    order = None
    if difference > 0:
        order = "A->B"
    elif difference < 0:
        order = "B->A"
    return OrderDecision(a / length_a, b / length_b, order)
