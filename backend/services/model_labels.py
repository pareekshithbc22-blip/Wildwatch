"""What the trained models' class names mean outside the app: non-animal sounds, and scientific names."""
from __future__ import annotations

import re
from typing import Optional

from .ecology import SPECIES

# Keep in step with NON_ANIMAL_SOUNDS in frontend/src/lib/sounds.ts.
NON_ANIMAL_SOUNDS = frozenset({
    "airplane", "breathing", "brushing_teeth", "can_opening", "car_horn", "church_bells", "clapping",
    "clock_alarm", "clock_tick", "coughing", "crackling_fire", "crying_baby", "door_wood_creaks",
    "door_wood_knock", "drinking_sipping", "engine", "fireworks", "footsteps", "glass_breaking", "hand_saw",
    "helicopter", "keyboard_typing", "laughing", "mouse_click", "pouring_water", "sea_waves", "silence", "siren",
    "sneezing", "snoring", "thunderstorm", "toilet_flush", "train", "vacuum_cleaner", "washing_machine",
    "water_drops",
})

# Class name -> the narrowest scientific name that is certain. Classes that cover many species map to a
# family or order rather than to a species the model never claimed.
_SCIENTIFIC: dict[str, str] = {
    "Antelope": "Bovidae", "Badger": "Mustelidae", "Bat": "Chiroptera", "Bear": "Ursidae", "Bee": "Apidae",
    "Beetle": "Coleoptera", "Boa": "Boidae", "Boar": "Sus scrofa", "Butterfly": "Lepidoptera",
    "Black-headed Royal Snake (Non-venomous)": "Spalerosophis atriceps", "Cat": "Felis catus",
    "Caterpillar": "Lepidoptera", "Chameleon": "Chamaeleonidae", "Chimpanzee": "Pan troglodytes",
    "Cobra (Venomous)": "Naja", "Cockroach": "Blattodea", "Common Krait (Venomous)": "Bungarus caeruleus",
    "Common Trinket Snake (Non-venomous)": "Coelognathus helena", "Cow": "Bos taurus", "Coyote": "Canis latrans",
    "Crab": "Decapoda", "Crocodile / Alligator": "Crocodylia", "Crow": "Corvus", "Dog": "Canis familiaris",
    "Dolphin": "Delphinidae", "Donkey": "Equus asinus", "Dragonfly": "Odonata", "Duck": "Anatidae",
    "Eagle": "Accipitridae", "Fly": "Diptera", "Fox": "Vulpes", "Frog": "Anura", "Gecko": "Gekkonidae",
    "Goat": "Capra hircus", "Goldfish": "Carassius auratus", "Goose": "Anser", "Gorilla": "Gorilla",
    "Grasshopper": "Orthoptera", "Hamster": "Cricetidae", "Hare": "Lepus", "Hedgehog": "Erinaceidae",
    "Hippopotamus": "Hippopotamus amphibius", "Hornbill": "Bucerotidae", "Horse": "Equus caballus",
    "Hummingbird": "Trochilidae", "Hyena": "Hyaenidae", "Iguana": "Iguanidae",
    "Indian Boa (Non-venomous)": "Eryx", "Indian Cat Snake (Venomous)": "Boiga", "Jellyfish": "Scyphozoa",
    "Kangaroo": "Macropodidae", "Keelback (Non-venomous)": "Colubridae", "Koala": "Phascolarctos cinereus",
    "Kukri Snake (Non-venomous)": "Oligodon", "Ladybug": "Coccinellidae", "Lion": "Panthera leo",
    "Lizard": "Squamata", "Lobster": "Nephropidae", "Mosquito": "Culicidae", "Moth": "Lepidoptera", "Mouse": "Muridae",
    "Octopus": "Octopoda", "Okapi": "Okapia johnstoni", "Orangutan": "Pongo", "Otter": "Mustelidae",
    "Owl": "Strigiformes", "Ox": "Bos taurus", "Oyster": "Ostreidae", "Panda": "Ailuropoda melanoleuca",
    "Parrot": "Psittaciformes", "Pelecaniformes (Pelican / Heron)": "Pelecaniformes", "Penguin": "Spheniscidae",
    "Pig": "Sus scrofa", "Pigeon": "Columbidae", "Pit Viper (Venomous)": "Viperidae", "Porcupine": "Hystricidae",
    "Possum": "Didelphidae", "Python (Non-venomous)": "Pythonidae", "Raccoon": "Procyon lotor",
    "Racer Snake (Non-venomous)": "Colubridae", "Rat": "Rattus", "Rat Snake (Non-venomous)": "Ptyas mucosa",
    "Reindeer": "Rangifer tarandus", "Rhinoceros": "Rhinocerotidae", "Russell's Viper (Venomous)": "Daboia russelii",
    "Salamander": "Caudata", "Sandpiper": "Scolopacidae", "Saw-scaled Viper (Venomous)": "Echis carinatus",
    "Seahorse": "Hippocampus", "Seal": "Phocidae", "Shark": "Elasmobranchii", "Sheep": "Ovis aries",
    "Snake": "Squamata", "Sparrow": "Passeridae", "Squid": "Cephalopoda", "Squirrel": "Sciuridae",
    "Starfish": "Asteroidea", "Swan": "Cygnus", "Toad": "Bufonidae", "Turkey": "Meleagris gallopavo",
    "Turtle": "Testudines", "Whale": "Cetacea", "Wolf": "Canis lupus", "Wolf Snake (Non-venomous)": "Lycodon",
    "Wombat": "Vombatidae", "Woodpecker": "Picidae", "Zebra": "Equus quagga",
    # audio classes
    "chirping_birds": "Aves", "hen": "Gallus gallus", "rooster": "Gallus gallus", "crickets": "Gryllidae",
    "insects": "Insecta",
}


def is_animal(label: Optional[str]) -> bool:
    """False for noise classes, an empty frame and the trained model's non-animal sounds."""
    if not label or label in NON_ANIMAL_SOUNDS:
        return False
    s = SPECIES.get(label)
    return not (s and s.is_noise)


# Audio classes that name a whole group -> the animals the image model may name for the same call.
_GROUPS: dict[str, frozenset[str]] = {
    "chirping_birds": frozenset({"Crow", "Duck", "Eagle", "Goose", "Hornbill", "Hummingbird", "Owl", "Parrot",
                                 "Pelecaniformes (Pelican / Heron)", "Pigeon", "Sandpiper", "Sparrow", "Swan", "Turkey",
                                 "Woodpecker"}),
    "insects": frozenset({"Bee", "Beetle", "Butterfly", "Cockroach", "Dragonfly", "Fly", "Grasshopper", "Mosquito", "Moth"}),
    "crickets": frozenset({"Grasshopper"}),
    "Frog": frozenset({"Toad"}),
}
_RAPTORS = ("Accipiter ", "Aegypius ", "Aquila ", "Busarellus ", "Buteo ", "Buteogallus ", "Chondrohierax ",
            "Circaetus ", "Circus ")


def same_group(image_label: Optional[str], audio_label: Optional[str]) -> bool:
    """True when the sound class is a group that the animal in the photo belongs to."""
    if not image_label or audio_label not in _GROUPS:
        return False
    if image_label in _GROUPS[audio_label]:
        return True
    s = SPECIES.get(image_label)
    return audio_label == "chirping_birds" and (bool(s and s.taxon == "Bird") or image_label.startswith(_RAPTORS))


def non_animal_share(pred: dict) -> float:
    """How much of the audio model's confidence is on non-animal classes. Older records kept only the top five."""
    if pred.get("non_animal_prob") is not None:
        return float(pred["non_animal_prob"])
    return float(sum(r["prob"] for r in pred.get("ranked", []) if not is_animal(r["label"])))


def display_name(label: Optional[str]) -> Optional[str]:
    """Readable name: "Nilgiri Tahr", "Chirping birds"."""
    if not label:
        return None
    if label in SPECIES:
        return SPECIES[label].common
    text = label.removeprefix("custom_").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def scientific_name(label: Optional[str], display: Optional[str] = None) -> Optional[str]:
    """Scientific name to look a class up by, or None when it has none."""
    if not is_animal(label):
        return None
    if label in SPECIES:
        return SPECIES[label].scientific
    if label in _SCIENTIFIC:
        return _SCIENTIFIC[label]
    # The image model names raptors by binomial ("Accipiter Badius"); reviewers may name a taxon that way too.
    text = (display or label) if label.startswith("custom_") else label
    m = re.match(r"^([A-Z][a-z]{2,}) ([A-Za-z][a-z]{2,})$", text.strip())
    if m:
        return f"{m[1]} {m[2].lower()}"
    m = re.match(r"^([A-Z][a-z]{2,}) sp\b", text.strip())
    return m[1] if m else None
