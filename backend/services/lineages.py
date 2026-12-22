"""Classification of every trained model class outside the 15 reference species, so none is left out of the tree.

Keyed by the scientific name in model_labels. Taken from the GBIF backbone on 22 December 2026, with the ranks GBIF leaves
out or files differently set by hand: reptile orders sit under Reptilia, whales under Artiodactyla and bony
fish under Actinopterygii. A rank is None when the class covers several groups at that level.
"""
from __future__ import annotations

from typing import Optional

Row = tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]    # phylum, class, order, family, genus

# (phylum, class, order) -> {family: names of that family}. A bare genus or binomial carries its own genus.
_GROUPS: dict[tuple[str, Optional[str], Optional[str]], dict[Optional[str], str]] = {
    ("Chordata", "Aves", None): {None: "Aves"},
    ("Chordata", "Aves", "Accipitriformes"): {
        "Accipitridae": "Accipitridae, Accipiter badius, Accipiter cooperii, Accipiter gentilis, Accipiter nisus, "
                        "Accipiter striatus, Accipiter trivirgatus, Aegypius monachus, Aquila audax, Aquila chrysaetos, "
                        "Aquila heliaca, Aquila nipalensis, Aquila rapax, Busarellus nigricollis, Buteo albonotatus, "
                        "Buteo brachyurus, Buteo buteo, Buteo jamaicensis, Buteo lagopus, Buteo lineatus, "
                        "Buteo plagiatus, Buteo platypterus, Buteo regalis, Buteo rufinus, Buteo rufofuscus, "
                        "Buteo swainsoni, Buteogallus anthracinus, Buteogallus meridionalis, Buteogallus urubitinga, "
                        "Chondrohierax uncinatus, Circaetus cinereus, Circaetus gallicus, Circus aeruginosus, "
                        "Circus approximans, Circus cyaneus, Circus hudsonius"},
    ("Chordata", "Aves", "Anseriformes"): {"Anatidae": "Anatidae, Anser, Cygnus"},
    ("Chordata", "Aves", "Apodiformes"): {"Trochilidae": "Trochilidae"},
    ("Chordata", "Aves", "Bucerotiformes"): {"Bucerotidae": "Bucerotidae"},
    ("Chordata", "Aves", "Charadriiformes"): {"Scolopacidae": "Scolopacidae"},
    ("Chordata", "Aves", "Columbiformes"): {"Columbidae": "Columbidae"},
    ("Chordata", "Aves", "Galliformes"): {"Phasianidae": "Gallus gallus, Meleagris gallopavo"},
    ("Chordata", "Aves", "Passeriformes"): {"Corvidae": "Corvus", "Passeridae": "Passeridae"},
    ("Chordata", "Aves", "Pelecaniformes"): {None: "Pelecaniformes"},
    ("Chordata", "Aves", "Piciformes"): {"Picidae": "Picidae"},
    ("Chordata", "Aves", "Psittaciformes"): {None: "Psittaciformes"},
    ("Chordata", "Aves", "Sphenisciformes"): {"Spheniscidae": "Spheniscidae"},
    ("Chordata", "Aves", "Strigiformes"): {None: "Strigiformes"},
    ("Chordata", "Mammalia", "Artiodactyla"): {
        None: "Cetacea", "Bovidae": "Bovidae, Bos taurus, Capra hircus, Ovis aries", "Cervidae": "Rangifer tarandus",
        "Delphinidae": "Delphinidae", "Giraffidae": "Okapia johnstoni", "Hippopotamidae": "Hippopotamus amphibius",
        "Suidae": "Sus scrofa"},
    ("Chordata", "Mammalia", "Carnivora"): {
        "Canidae": "Canis familiaris, Canis latrans, Canis lupus, Vulpes", "Felidae": "Felis catus, Panthera leo",
        "Hyaenidae": "Hyaenidae", "Mustelidae": "Mustelidae", "Phocidae": "Phocidae", "Procyonidae": "Procyon lotor",
        "Ursidae": "Ursidae, Ailuropoda melanoleuca"},
    ("Chordata", "Mammalia", "Chiroptera"): {None: "Chiroptera"},
    ("Chordata", "Mammalia", "Didelphimorphia"): {"Didelphidae": "Didelphidae"},
    ("Chordata", "Mammalia", "Diprotodontia"): {
        "Macropodidae": "Macropodidae", "Phascolarctidae": "Phascolarctos cinereus", "Vombatidae": "Vombatidae"},
    ("Chordata", "Mammalia", "Eulipotyphla"): {"Erinaceidae": "Erinaceidae"},
    ("Chordata", "Mammalia", "Lagomorpha"): {"Leporidae": "Lepus"},
    ("Chordata", "Mammalia", "Perissodactyla"): {
        "Equidae": "Equus asinus, Equus caballus, Equus quagga", "Rhinocerotidae": "Rhinocerotidae"},
    ("Chordata", "Mammalia", "Primates"): {"Hominidae": "Gorilla, Pan troglodytes, Pongo"},
    ("Chordata", "Mammalia", "Rodentia"): {
        "Cricetidae": "Cricetidae", "Hystricidae": "Hystricidae", "Muridae": "Muridae, Rattus", "Sciuridae": "Sciuridae"},
    ("Chordata", "Reptilia", "Crocodylia"): {None: "Crocodylia"},
    ("Chordata", "Reptilia", "Testudines"): {None: "Testudines"},
    ("Chordata", "Reptilia", "Squamata"): {
        None: "Squamata", "Boidae": "Boidae", "Chamaeleonidae": "Chamaeleonidae",
        "Colubridae": "Colubridae, Boiga, Coelognathus helena, Lycodon, Oligodon, Ptyas mucosa, Spalerosophis atriceps",
        "Elapidae": "Bungarus caeruleus, Naja", "Erycidae": "Eryx", "Gekkonidae": "Gekkonidae", "Iguanidae": "Iguanidae",
        "Pythonidae": "Pythonidae", "Viperidae": "Viperidae, Daboia russelii, Echis carinatus"},
    ("Chordata", "Amphibia", "Anura"): {None: "Anura", "Bufonidae": "Bufonidae"},
    ("Chordata", "Amphibia", "Caudata"): {None: "Caudata"},
    ("Chordata", "Actinopterygii", "Cypriniformes"): {"Cyprinidae": "Carassius auratus"},
    ("Chordata", "Actinopterygii", "Syngnathiformes"): {"Syngnathidae": "Hippocampus"},
    ("Chordata", "Elasmobranchii", None): {None: "Elasmobranchii"},
    ("Arthropoda", "Insecta", None): {None: "Insecta"},
    ("Arthropoda", "Insecta", "Blattodea"): {None: "Blattodea"},
    ("Arthropoda", "Insecta", "Coleoptera"): {None: "Coleoptera", "Coccinellidae": "Coccinellidae"},
    ("Arthropoda", "Insecta", "Diptera"): {None: "Diptera", "Culicidae": "Culicidae"},
    ("Arthropoda", "Insecta", "Hymenoptera"): {"Apidae": "Apidae"},
    ("Arthropoda", "Insecta", "Lepidoptera"): {None: "Lepidoptera"},
    ("Arthropoda", "Insecta", "Odonata"): {None: "Odonata"},
    ("Arthropoda", "Insecta", "Orthoptera"): {None: "Orthoptera", "Gryllidae": "Gryllidae"},
    ("Arthropoda", "Malacostraca", "Decapoda"): {None: "Decapoda", "Nephropidae": "Nephropidae"},
    ("Mollusca", "Bivalvia", "Ostreida"): {"Ostreidae": "Ostreidae"},
    ("Mollusca", "Cephalopoda", None): {None: "Cephalopoda"},
    ("Mollusca", "Cephalopoda", "Octopoda"): {None: "Octopoda"},
    ("Echinodermata", "Asteroidea", None): {None: "Asteroidea"},
    ("Cnidaria", "Scyphozoa", None): {None: "Scyphozoa"},
}


def _rows() -> dict[str, Row]:
    out: dict[str, Row] = {}
    for (phylum, cls, order), families in _GROUPS.items():
        for family, names in families.items():
            for name in names.split(", "):
                genus = name.split()[0] if name not in (cls, order, family) and name != "Cetacea" else None
                out[name] = (phylum, cls, order, family, genus)
    return out


LINEAGES = _rows()

FAMILY_COMMON = {
    "Accipitridae": "Hawks, eagles and kites", "Anatidae": "Ducks, geese and swans", "Apidae": "Bees",
    "Boidae": "Boas", "Bucerotidae": "Hornbills", "Bufonidae": "True toads", "Chamaeleonidae": "Chameleons",
    "Coccinellidae": "Ladybirds", "Colubridae": "Colubrid snakes", "Columbidae": "Pigeons and doves",
    "Corvidae": "Crows and jays", "Cricetidae": "Hamsters and voles", "Culicidae": "Mosquitoes",
    "Cyprinidae": "Carps and minnows", "Delphinidae": "Oceanic dolphins", "Didelphidae": "Opossums",
    "Elapidae": "Cobras and kraits", "Equidae": "Horses, asses and zebras", "Erinaceidae": "Hedgehogs",
    "Erycidae": "Sand boas", "Gekkonidae": "Geckos", "Giraffidae": "Giraffes and okapi", "Gryllidae": "True crickets",
    "Hippopotamidae": "Hippopotamuses", "Hominidae": "Great apes", "Hyaenidae": "Hyenas",
    "Hystricidae": "Old World porcupines", "Iguanidae": "Iguanas", "Leporidae": "Hares and rabbits",
    "Macropodidae": "Kangaroos and wallabies", "Muridae": "Old World rats and mice",
    "Mustelidae": "Otters, badgers and weasels", "Nephropidae": "Clawed lobsters", "Ostreidae": "True oysters",
    "Passeridae": "Old World sparrows", "Phascolarctidae": "Koala", "Phocidae": "True seals", "Picidae": "Woodpeckers",
    "Procyonidae": "Raccoons and coatis", "Pythonidae": "Pythons", "Rhinocerotidae": "Rhinoceroses",
    "Sciuridae": "Squirrels", "Scolopacidae": "Sandpipers and snipes", "Spheniscidae": "Penguins", "Suidae": "Pigs",
    "Syngnathidae": "Seahorses and pipefish", "Trochilidae": "Hummingbirds", "Ursidae": "Bears", "Viperidae": "Vipers",
    "Vombatidae": "Wombats",
}
