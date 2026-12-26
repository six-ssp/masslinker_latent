"""Fixed channel controls used before the learned member projection."""
from ..members import PathwayMembers
from ..members.profiles import scale_profiles


def profile_channels(members: PathwayMembers, values, measured, mode, *, hidden=None):
    """Return named pathway rows and observed member flags for a single control.

    Windows retain their own positions. The degree normalization in
    PathwayMembers preserves dot products, so an inner-product-only evaluator
    can use the compact, unduplicated channel array. Do not append the flags
    to the readout or standardize again after expansion.
    """
    choices = {"area": slice(1), "two": slice(2), "shape": slice(1, None), "five": slice(5)}
    if not isinstance(mode, str) or mode not in choices:
        raise ValueError("expected area, two, shape or five")
    keep = members.visible(measured, hidden)
    values = scale_profiles(values, keep)[..., choices[mode]]
    slots, flags = members(values, keep)
    return slots.flatten(2), flags
