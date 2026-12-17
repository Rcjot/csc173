"""Namespace-aware Camera Raw Develop-settings helpers."""

from __future__ import annotations

import xml.etree.ElementTree as ET


CRS_NAMESPACE = "http://ns.adobe.com/camera-raw-settings/1.0/"


def parse_active_settings(xmp: str | bytes) -> dict[str, str]:
    root = ET.fromstring(xmp)
    for description in root.iter():
        if not str(description.tag).endswith("}Description"):
            continue
        if str(description.get(f"{{{CRS_NAMESPACE}}}HasSettings")).lower() != "true":
            continue
        return {
            str(key).rsplit("}", 1)[-1]: str(value)
            for key, value in description.attrib.items()
            if str(key).startswith(f"{{{CRS_NAMESPACE}}}")
        }
    raise ValueError("No RDF Description with crs:HasSettings=True")
