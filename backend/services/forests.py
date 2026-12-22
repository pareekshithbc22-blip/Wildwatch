"""Lookup table of Indian forest reserves, national parks and wildlife sanctuaries.

Coordinates are approximate reserve centres; `r_km` is a rough radius used to decide
whether a GPS point falls inside the reserve. Values are reference data for the demo
and should be checked against official boundaries (e.g. NTCA, state forest departments).
"""
from __future__ import annotations

import math
from typing import Optional

NBR = "Nilgiri Biosphere Reserve"
WG = "Western Ghats"

# name, kind, state, lat, lon, radius km, forest type, ecological zone, significance
_RAW = [
    ("Mudumalai Tiger Reserve", "Tiger Reserve", "Tamil Nadu", 11.58, 76.57, 22, "Dry & moist deciduous forest", f"{NBR}, {WG}",
     "Core of the Nilgiri elephant corridor along the Moyar river; tiger, gaur, dhole and leopard."),
    ("Bandipur Tiger Reserve", "Tiger Reserve", "Karnataka", 11.66, 76.50, 28, "Dry deciduous forest", f"{NBR}, {WG}",
     "Part of one of the largest contiguous tiger and Asian elephant landscapes in India."),
    ("Nagarhole National Park", "Tiger Reserve", "Karnataka", 12.05, 76.15, 25, "Moist deciduous forest", f"{NBR}, {WG}",
     "Among the highest tiger and prey densities in Asia; Kabini backwaters draw large elephant herds."),
    ("Wayanad Wildlife Sanctuary", "Wildlife Sanctuary", "Kerala", 11.72, 76.25, 18, "Moist deciduous forest", f"{NBR}, {WG}",
     "Links Nagarhole, Bandipur and Mudumalai into a single protected block."),
    ("Mukurthi National Park", "National Park", "Tamil Nadu", 11.27, 76.51, 12, "Shola forest & montane grassland", f"{NBR}, {WG}",
     "Upper Nilgiris shola–grassland mosaic and a stronghold of the endangered Nilgiri tahr."),
    ("Nilgiris Upper Plateau (Shola reserves)", "Reserved Forest", "Tamil Nadu", 11.38, 76.72, 24, "Shola forest & montane grassland", f"{NBR}, {WG}",
     "High-altitude sky-island sholas with endemic laughingthrushes, flycatchers and shrub frogs."),
    ("Silent Valley National Park", "National Park", "Kerala", 11.08, 76.44, 12, "Tropical evergreen forest", f"{NBR}, {WG}",
     "Undisturbed rainforest core; lion-tailed macaque habitat and a landmark of Indian conservation."),
    ("Sathyamangalam Tiger Reserve", "Tiger Reserve", "Tamil Nadu", 11.55, 77.20, 30, "Dry deciduous & scrub forest", f"{NBR}, Western–Eastern Ghats junction",
     "Bridges the Western and Eastern Ghats for tigers and elephants."),
    ("Anamalai Tiger Reserve", "Tiger Reserve", "Tamil Nadu", 10.40, 76.95, 25, "Tropical evergreen & moist deciduous", f"Anamalai hills, {WG}",
     "Rich Western Ghats endemism including lion-tailed macaque and Nilgiri tahr."),
    ("Eravikulam National Park", "National Park", "Kerala", 10.17, 77.06, 10, "Shola forest & montane grassland", f"Anamalai hills, {WG}",
     "Holds the largest surviving population of the Nilgiri tahr."),
    ("Periyar Tiger Reserve", "Tiger Reserve", "Kerala", 9.47, 77.17, 25, "Tropical evergreen & moist deciduous", f"Cardamom hills, {WG}",
     "Reservoir-centred reserve known for elephants and community-led conservation."),
    ("Kalakad Mundanthurai Tiger Reserve", "Tiger Reserve", "Tamil Nadu", 8.60, 77.35, 22, "Tropical evergreen & dry deciduous", f"Agasthyamalai, {WG}",
     "Southernmost tiger reserve of the Western Ghats, within the Agasthyamalai Biosphere Reserve."),
    ("Kudremukh National Park", "National Park", "Karnataka", 13.20, 75.25, 18, "Tropical evergreen & montane grassland", f"Central {WG}",
     "Large wet evergreen and grassland tract; headwaters of the Tunga and Bhadra rivers."),
    ("Bhadra Tiger Reserve", "Tiger Reserve", "Karnataka", 13.55, 75.65, 18, "Moist & dry deciduous forest", f"Central {WG}",
     "A model of successful village relocation and tiger recovery."),
    ("Kali (Dandeli–Anshi) Tiger Reserve", "Tiger Reserve", "Karnataka", 15.10, 74.55, 25, "Moist deciduous & semi-evergreen", f"Northern {WG}",
     "Hornbill country with black panther sightings along the Kali river."),
    ("Jim Corbett National Park", "Tiger Reserve", "Uttarakhand", 29.55, 78.77, 25, "Sal (moist deciduous) & riverine grassland", "Terai–Bhabar, Himalayan foothills",
     "India's first national park (1936); high tiger density along the Ramganga."),
    ("Rajaji National Park", "Tiger Reserve", "Uttarakhand", 30.05, 78.15, 20, "Sal & mixed deciduous forest", "Shivalik hills, Himalayan foothills",
     "North-western limit of the Asian elephant's range in India."),
    ("Kaziranga National Park", "Tiger Reserve", "Assam", 26.62, 93.35, 25, "Alluvial grassland & wetland", "Brahmaputra floodplain",
     "UNESCO World Heritage Site; most of the world's greater one-horned rhinos."),
    ("Manas National Park", "Tiger Reserve", "Assam", 26.72, 91.00, 22, "Alluvial grassland & semi-evergreen", "Eastern Himalayan foothills",
     "UNESCO World Heritage Site; pygmy hog and golden langur habitat."),
    ("Namdapha National Park", "Tiger Reserve", "Arunachal Pradesh", 27.50, 96.40, 30, "Tropical evergreen & montane forest", "Eastern Himalaya biodiversity hotspot",
     "Spans 200 m to over 4,500 m and holds tiger, leopard, clouded leopard and snow leopard."),
    ("Gir National Park", "National Park", "Gujarat", 21.13, 70.82, 25, "Dry deciduous forest & scrub", "Kathiawar–Gir dry forests",
     "The last wild home of the Asiatic lion."),
    ("Sundarbans Tiger Reserve", "Tiger Reserve", "West Bengal", 21.95, 88.90, 35, "Mangrove forest", "Ganges–Brahmaputra delta",
     "UNESCO World Heritage Site; the world's largest mangrove forest with swimming tigers."),
    ("Bhitarkanika National Park", "National Park", "Odisha", 20.70, 86.90, 15, "Mangrove forest & wetland", "Brahmani–Baitarani delta",
     "Largest population of estuarine crocodiles in India."),
    ("Simlipal Tiger Reserve", "Tiger Reserve", "Odisha", 21.80, 86.30, 30, "Moist deciduous (sal) forest", "Eastern Ghats / Chota Nagpur",
     "A biosphere reserve with rare melanistic tigers."),
    ("Kanha Tiger Reserve", "Tiger Reserve", "Madhya Pradesh", 22.33, 80.61, 25, "Sal & moist deciduous forest, meadows", "Central Indian highlands (Maikal hills)",
     "Saved the hard-ground barasingha from extinction."),
    ("Pench Tiger Reserve", "Tiger Reserve", "Madhya Pradesh", 21.70, 79.30, 20, "Dry & moist deciduous (teak) forest", "Satpura–Maikal landscape",
     "Teak forest on the Pench river; a central-India tiger stronghold."),
    ("Bandhavgarh Tiger Reserve", "Tiger Reserve", "Madhya Pradesh", 23.70, 81.00, 20, "Sal & mixed deciduous forest", "Vindhya hills, Central India",
     "Among the highest tiger densities in India."),
    ("Satpura Tiger Reserve", "Tiger Reserve", "Madhya Pradesh", 22.50, 78.40, 25, "Moist & dry deciduous forest", "Satpura range, Central India",
     "Rugged sandstone gorges where Western Ghats and Himalayan species meet."),
    ("Tadoba-Andhari Tiger Reserve", "Tiger Reserve", "Maharashtra", 20.25, 79.35, 20, "Dry deciduous (teak) forest", "Central Indian highlands",
     "Maharashtra's oldest and largest tiger reserve."),
    ("Ranthambore Tiger Reserve", "Tiger Reserve", "Rajasthan", 26.02, 76.50, 20, "Dry deciduous forest & scrub", "Aravalli–Vindhya junction",
     "Dry-forest tigers among lakes and ruins at the edge of the Thar."),
    ("Sariska Tiger Reserve", "Tiger Reserve", "Rajasthan", 27.30, 76.40, 18, "Dry deciduous forest & scrub", "Aravalli range",
     "First reserve in India where tigers were successfully reintroduced."),
    ("Keoladeo National Park", "National Park", "Rajasthan", 27.17, 77.52, 6, "Wetland & dry grassland", "Gangetic plain wetlands",
     "UNESCO World Heritage Site; a major wintering ground for waterbirds."),
    ("Desert National Park", "National Park", "Rajasthan", 26.30, 70.60, 40, "Thar desert scrub & grassland", "Thar desert",
     "Last refuge of the critically endangered great Indian bustard."),
    ("Great Himalayan National Park", "National Park", "Himachal Pradesh", 31.80, 77.55, 22, "Temperate & alpine forest", "Western Himalaya",
     "UNESCO World Heritage Site; western tragopan and Himalayan musk deer."),
]

REGIONS = [
    {"name": n, "kind": k, "state": st, "lat": la, "lon": lo, "r_km": r, "forest_type": ft, "zone": z, "significance": sg}
    for n, k, st, la, lo, r, ft, z, sg in _RAW
]


def _km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def nearest_region(lat: Optional[float], lon: Optional[float]) -> Optional[dict]:
    """Nearest mapped forest region to a GPS point, with distance and whether it is inside."""
    if lat is None or lon is None:
        return None
    scored = [(g, _km(lat, lon, g["lat"], g["lon"])) for g in REGIONS]
    inside = [x for x in scored if x[1] <= x[0]["r_km"]]
    best = min(inside, key=lambda x: x[1] / x[0]["r_km"])[0] if inside else min(scored, key=lambda x: x[1] - x[0]["r_km"])[0]
    d = _km(lat, lon, best["lat"], best["lon"])
    inside = d <= best["r_km"]
    return {**best, "distance_km": round(d, 1), "inside": inside,
            "match": "inside" if inside else ("near" if d <= best["r_km"] + 40 else "nearest")}
