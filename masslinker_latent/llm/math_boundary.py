"""Fixed arithmetic SFT fixtures. No card input, patient data or lookups."""
from .protocol import WARN, select


def _pairs():
    # Opposing, nonzero operands cancel exactly, with both sign orders.
    for x in (.031, .125, .25, .479, .8, 1.25):
        yield x, -x
        yield -x, x
    # Alternate which operand determines the sign of a high margin.
    for i, x in enumerate((.5, .55, .625, .8, 1.125)):
        for sign in (1, -1):
            pair = (sign * (2*x + .25), -sign * .25)
            yield pair[::-1] if i % 2 else pair
    for x in (.25, .29, .335, .41, .49):
        for sign in (1, -1):
            yield sign * (x - .125), sign * (x + .125)


def _direction(i):
    return "positive" if i % 4 in (0, 1) else "negative"


def synthetic_cards() -> list[dict]:
    """Return the same 12 zero, 10 high-conflict and 10 middle cards per fit.

    IDs are grammar placeholders only. Use these directly as SFT examples,
    never in retrieval, the held-out panel or the donor permutation.
    """
    cards = []
    for i, (g, b) in enumerate(_pairs()):
        a = (g + b) / 2
        state = ("discordant" if g*b < 0 else
                 "concordant_positive" if g > 0 else "concordant_negative")
        band = "low" if abs(a) < .25 else "middle" if abs(a) < .5 else "high"
        flags = {k: bool((i * 7) & (1 << j)) for j, k in enumerate(WARN)}
        qc = dict(z_g=g, z_b_ref10_mean=b, joint_a0_ref10=a, track_agreement=state,
                  margin_band=band, **flags, fullspec_source_ood=True)
        paths = [[f"hsa{90001 + 5*i + j}", _direction(i+j)] for j in range(5)]
        bins = []
        for j in range(10):
            left = (150 + (97*i + 137*j) % 2400) / 2
            bins.append([left, left + .5, _direction(i-j)])
        papers = []
        if band != "middle":
            for j, role in enumerate(("biofluid_abstract", "mechanism_background_only")[:i % 3]):
                papers.append([str(99990001 + 2*i + j), role,
                               "Synthetic arithmetic placeholder.", paths[j][0]])
        cards.append(select(dict(qc=qc, pathways=paths, bins=bins, literature=papers)))
    return cards
