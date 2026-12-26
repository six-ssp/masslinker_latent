"""Opt-in compatibility filter for mzML containing explicit optical spectra.

encode_manifest exposes this only through an explicit filter_strategy. Existing
filter_version=1 encodings retain their original behavior and identity. A caller
using this wrapper directly must record FILTER_COMPATIBILITY_ID in its provenance.
"""
import copy
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from .encode import expand_refs, filter_ms1, tag

FILTER_COMPATIBILITY_ID = "explicit_optical_spectrum_skip_v1"
_OPTICAL = "MS:1000804"  # PSI-MS: electromagnetic radiation spectrum
_WAVELENGTH_ARRAY = "MS:1000617"
_MZ_ARRAY = "MS:1000514"
_MASS_SPECTRUM_TERMS = {"MS:1000511", "MS:1000579", "MS:1000580",
                        "MS:1000130", "MS:1000129"}


def _is_explicit_optical(spectrum):
    direct = {e.attrib.get("accession") for e in spectrum if tag(e) == "cvParam"}
    if _OPTICAL not in direct:
        return False
    all_terms = {e.attrib.get("accession") for e in spectrum.iter() if tag(e) == "cvParam"}
    if direct & _MASS_SPECTRUM_TERMS or _MZ_ARRAY in all_terms:
        raise ValueError("Conflicting optical and mass spectrum metadata")
    if _WAVELENGTH_ARRAY not in all_terms:
        raise ValueError("Explicit optical spectrum is missing its wavelength array")
    return True


def _remove_optical_mzml(source, destination):
    """Return optical count for mzML, or None to leave mzXML on its old path."""
    refs, fmt, skipped = {}, None, 0
    ET.register_namespace("", "http://psi.hupo.org/ms/mzml")
    with open(destination, "wb") as out:
        for event, element in ET.iterparse(source, events=("start", "end")):
            name = tag(element)
            if event == "start":
                if fmt is None and name in {"mzML", "mzXML"}:
                    fmt = name
                    if fmt == "mzXML":
                        return None
                    out.write(b'<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>')
                continue
            if name == "referenceableParamGroup":
                refs[element.attrib["id"]] = [copy.deepcopy(c) for c in element]
                element.clear()
            elif fmt == "mzML" and name == "spectrum":
                expand_refs(element, refs)
                if _is_explicit_optical(element):
                    skipped += 1
                else:
                    out.write(ET.tostring(element, encoding="utf-8"))
                element.clear()
        if fmt != "mzML":
            raise ValueError("Expected uncompressed mzML or mzXML")
        out.write(b"</spectrumList></run></mzML>")
    return skipped


def filter_ms1_optical(source, destination, polarity):
    """Skip positively identified optical spectra, then use the strict MS1 filter.

    Unknown spectra still require an explicit MS level; no level or polarity is
    inferred. A purely optical file still fails the minimum usable-MS1 check.
    The source file is read only. Returned counts include a separate optical count.
    """
    if polarity not in {"positive", "negative"}:
        raise ValueError("Explicit positive/negative polarity required")
    with tempfile.TemporaryDirectory(prefix="masslinker_optical_") as tmp:
        filtered = Path(tmp)/"mass_spectra.mzML"
        skipped = _remove_optical_mzml(source, filtered)
        counts = filter_ms1(filtered if skipped else source, destination, polarity)
    counts["non_mass_spectra"] = skipped or 0
    counts["scans"] += skipped or 0
    return counts
