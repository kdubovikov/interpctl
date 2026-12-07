"""Landmark -> city datasets for the page's worked examples (scripts/site_cases.sh).

Two disjoint sets: `gate` is used by the edit gate (case 3); `heldout` is registered for the claim (case 4) before any op
computes on it. Each item's metric is logit(correct city) - logit(foil city), the foil being a fixed rotation of the city
list. One source per item (each city appears once per set), so the claim has 24 independent sources."""

import json
import sys
from pathlib import Path

GATE = [("Eiffel Tower", "Paris"), ("Colosseum", "Rome"), ("Brandenburg Gate", "Berlin"), ("Big Ben", "London"),
        ("Sagrada Familia", "Barcelona"), ("Acropolis", "Athens"), ("Kremlin", "Moscow"),
        ("Golden Gate Bridge", "San Francisco"), ("Space Needle", "Seattle"), ("Burj Khalifa", "Dubai"),
        ("Forbidden City", "Beijing"), ("Sydney Opera House", "Sydney"), ("Leaning Tower", "Pisa"),
        ("Rijksmuseum", "Amsterdam"), ("Hagia Sophia", "Istanbul"), ("Christ the Redeemer statue", "Rio"),
        ("Prado Museum", "Madrid"), ("Charles Bridge", "Prague"), ("Little Mermaid statue", "Copenhagen"),
        ("CN Tower", "Toronto")]
HELDOUT = [("Louvre", "Paris"), ("Trevi Fountain", "Rome"), ("Reichstag building", "Berlin"), ("Tower Bridge", "London"),
           ("Park Güell", "Barcelona"), ("Parthenon", "Athens"), ("Red Square", "Moscow"),
           ("Alcatraz ferry", "San Francisco"), ("Pike Place Market", "Seattle"), ("Dubai Mall", "Dubai"),
           ("Temple of Heaven", "Beijing"), ("Bondi Beach", "Sydney"), ("Uffizi Gallery", "Florence"),
           ("Anne Frank House", "Amsterdam"), ("Blue Mosque", "Istanbul"), ("Copacabana beach", "Rio"),
           ("Retiro Park", "Madrid"), ("Prague Castle", "Prague"), ("Tivoli Gardens", "Copenhagen"),
           ("Royal Ontario Museum", "Toronto"), ("Brooklyn Bridge", "New York"), ("Hollywood sign", "Los Angeles"),
           ("Shibuya Crossing", "Tokyo"), ("Marina Bay Sands", "Singapore")]
CITIES = sorted({c for _, c in GATE + HELDOUT})


def items(rows, prefix):
    out = []
    for lm, city in rows:
        foil = CITIES[(CITIES.index(city) + 7) % len(CITIES)]
        out.append({"text": f"Fact: the {lm} is located in the city of", "group": city, "source": f"{prefix}:{city}",
                    "spans": {"subject": lm}, "metric": {"suffix": "", "a": " " + city, "b": " " + foil},
                    "meta": {"landmark": lm, "city": city, "foil": foil}})
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "ds_gate.json").write_text(json.dumps(items(GATE, "gate"), ensure_ascii=False))
    (out / "ds_heldout.json").write_text(json.dumps(items(HELDOUT, "claim"), ensure_ascii=False))
