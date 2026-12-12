"""Generate a larger synthetic vault: the 32 real public notes + many same-domain distractor
notes, so paraphrase queries face the same kind of competition as a 61k-chunk vault.

All invented. No private data. Distractor entity values are drawn from pools that never
contain the expected answers. On top of the built-in floor below, `build()` takes the
caller's `avoid` list (bench/public_bench.py passes the expected answers of every set it
will score) and drops any generated note containing one, so a distractor can never stand
in for a real answer.
"""
import os, random

HOMES = ["Birch", "Cedar", "Delta", "Elm", "Fjord", "Granite", "Harbor", "Ivory", "Juniper",
         "Kestrel", "Lantern", "Meadow", "Nord", "Orchid", "Pine", "Quarry", "Ridge", "Summit"]
PETNAMES = ["Milo", "Nala", "Otto", "Pepper", "Quill", "Rusty", "Sable", "Tessa", "Umi", "Vixen",
            "Wren", "Yara", "Ziggy", "Basil", "Cleo", "Dexter"]
BRANDS = ["Asus", "Netgear", "TP-Link", "Ubiquiti", "Zyxel", "Draytek", "Fritzbox", "Linksys"]
KINDS = ["router", "switch", "access point", "firewall"]
PROJECTS = ["Heron", "Ibis", "Kestrel", "Lynx", "Marten", "Nuthatch", "Ocelot", "Pelican"]
TEAMS = ["Ada", "Bo", "Cyrus", "Dana", "Emil", "Farah", "Gus", "Hana"]
CITIES = ["Tallinn", "Porto", "Ghent", "Utrecht", "Brno", "Turku", "Aarhus", "Ljubljana"]
FOODS = ["duck", "rabbit", "turkey", "lamb", "fish", "beef"]
SERVICES = ["Skyline Heating", "Copper Plumbing", "Nordwind Electric", "Bluebell Cleaning"]
SUBS = ["Filmbox", "Soundwave", "Paperline", "Cloudvault", "Gymly", "Readly"]
GARDEN = ["Gardener's Delight", "Marmande", "Sungold", "Roma", "San Marzano"]

# floor for standalone use; public_bench.py adds the expected answers of every set it scores
EXPECTED_FRAGMENTS = [
    "8443", "02:30", "8124", "8123", "chicken", "salmon", "Okafor", "09:15", "Brandt",
    "5.5 bar", "Black Krim", "Cafe Linde", "Overstory", "Savarez", "78 percent", "230 C",
    "March 2028", "15000 km", "make ship", "9302", "Mira", "Tomas", "database migration",
    "18 October", "Gothenburg", "NH-55821", "250 euro", "32 euro", "8KQ2L", "07:40",
    "lamb kibble", "Vasquez", "FV-30417", "Roadsure", "RS-77120", "9410", "Linnea", "Karim",
    "TLS certificate", "HL-L2350", "TN-2410", "1200 pages", "Janssens Heating", "1.5 bar",
    "silver loop", "hall drawer", "4417", "fuse box", "team-archive", "fireproof tin",
    "rooibos", "recycling", "13 euro", "17th", "Gamepass", "9 euro", "Nordhaven", "DS923",
    "vault-nas", "Canyon Roadlite", "Yamaha C40", "Skoda Enyaq", "Ironworks", "Casa Alfama",
    "Mikrotik", "Brother", "beagle", "second Thursday", "first Sunday", "Decided against",
    "design group", "The Overstory", "Offline-first",
]


def _note(home, rng):
    """Return (relpath, text) for one distractor note, chosen from ~10 templates."""
    t = rng.randrange(10)
    if t == 0:
        port = rng.choice([8118, 8120, 8121, 8122, 8126, 8199, 8440, 8441, 8442, 8444])
        return (f"Home/{home} gateway.md",
                f"# {home} gateway\nThe {home} gateway is a {rng.choice(BRANDS)} {rng.choice(KINDS)}. "
                f"Its admin page is served on port {port} over https.\n"
                f"Firmware updates happen on the {rng.choice(['second', 'third', 'last'])} "
                f"{rng.choice(['Monday', 'Wednesday', 'Saturday'])} of the month.\n")
    if t == 1:
        hh, mm = rng.choice([1, 2, 3, 4, 5, 23]), rng.choice([10, 15, 45, 50])
        return (f"Home/{home} storage.md",
                f"# {home} storage\nThe {home} storage box is a {rng.choice(['QNAP', 'TerraMaster', 'WD', 'Buffalo'])} "
                f"unit called {home.lower()}-store. Snapshots run nightly at {hh}:{mm:02d} and are copied "
                f"offsite on {rng.choice(['Mondays', 'Fridays', 'Saturdays'])}.\n")
    if t == 2:
        return (f"Pets/{rng.choice(PETNAMES)} {home}.md",
                f"# {rng.choice(PETNAMES)} the pet\n"
                f"This animal is {rng.choice(['a terrier', 'a spaniel', 'a tabby', 'a rabbit'])}. "
                f"It eats the {rng.choice(FOODS)} kibble every morning and dislikes the "
                f"{rng.choice(['doorbell', 'hairdryer', 'postman', 'leaf blower'])}.\n"
                f"The vet is Dr. {rng.choice(TEAMS)} on {rng.choice(['Mill Road', 'Elm Street', 'Park Lane'])}. "
                f"Boosters are due every {rng.choice(['February', 'June', 'August', 'December'])}.\n")
    if t == 3:
        return (f"Work/{rng.choice(PROJECTS)}.md",
                f"# Project {rng.choice(PROJECTS)}\n"
                f"This project ships with `{rng.choice(['make deploy', 'just push', 'task release', 'npm run ship'])}`. "
                f"The staging site is {rng.choice(PROJECTS).lower()}-stage.example.test on port "
                f"{rng.choice([9201, 9210, 9301, 9303, 9411, 9510, 9602])}.\n"
                f"Owner is {rng.choice(TEAMS)}, reviewer is {rng.choice(TEAMS)}.\n")
    if t == 4:
        return (f"Home/{home} heating.md",
                f"# {home} heating\nThe boiler at {home} is serviced every "
                f"{rng.choice(['March', 'May', 'July', 'October', 'November'])} by "
                f"{rng.choice(SERVICES)}. Pressure should sit between "
                f"{rng.choice(['1.0 and 1.3', '1.3 and 1.6', '1.6 and 1.9'])} bar.\n")
    if t == 5:
        return (f"Life/{home} insurance.md",
                f"# {home} insurance\nBuildings cover for {home} is with "
                f"{rng.choice(['Aegon', 'Vivium', 'Ethias', 'Baloise', 'P&V'])}, policy number "
                f"{rng.choice(['AB', 'CD', 'EF', 'GH'])}-{rng.randrange(10000, 99999)}, excess "
                f"{rng.choice([150, 200, 300, 400])} euro.\n")
    if t == 6:
        return (f"Life/{home} subscriptions.md",
                f"# {home} subscriptions\n| Service | Cost | Renews |\n|---|---|---|\n"
                f"| {rng.choice(SUBS)} | {rng.choice([4, 6, 8, 12, 14, 15])} euro | "
                f"{rng.choice([2, 5, 11, 19, 22, 28])}th |\n"
                f"| {rng.choice(SUBS)} | {rng.choice([5, 7, 10])} euro | "
                f"{rng.choice([1, 6, 12, 23])}th |\n")
    if t == 7:
        return (f"Hobbies/{home} garden.md",
                f"# {home} garden\nTomatoes were planted on "
                f"{rng.choice(['2 May', '20 May', '3 June'])}, variety {rng.choice(GARDEN)}, in the "
                f"{rng.choice(['north', 'east', 'west'])} bed. "
                f"{rng.choice(['Parsley', 'Coriander', 'Mint'])} goes next to them.\n")
    if t == 8:
        return (f"Travel/{rng.choice(CITIES)} trip.md",
                f"# {rng.choice(CITIES)} trip\nFlight to {rng.choice(CITIES)} departs "
                f"{rng.choice(['3 April', '11 July', '2 September'])} at "
                f"{rng.choice(['06:20', '08:05', '12:35', '18:55'])}. Hotel is "
                f"{rng.choice(['Hotel Nord', 'Casa Verde', 'The Lantern', 'Gasthof Adler'])}, "
                f"booking reference {rng.choice(['AB12C', 'XY99Q', 'PQ45Z', 'MN77T'])}.\n")
    return (f"Sessions/2026-0{rng.randrange(1, 9)} {home} log.md",
            f"# {home} log\n- 2026-0{rng.randrange(1, 9)}-{rng.randrange(10, 28)}: "
            f"{rng.choice(['Replaced the filter', 'Booked the inspection', 'Renewed the permit', 'Moved the shelf'])}.\n"
            f"- 2026-0{rng.randrange(1, 9)}-{rng.randrange(10, 28)}: "
            f"{rng.choice(['Cleaned the attic', 'Called the supplier', 'Paid the invoice'])}.\n")


def build(root, n=2000, seed=11, avoid=()):
    rng = random.Random(seed)
    wrote = 0
    seen = set()
    bail = 0
    banned = [f.lower() for f in EXPECTED_FRAGMENTS] + [f.lower() for f in avoid if f]
    while wrote < n and bail < n * 20:
        bail += 1
        rel, txt = _note(rng.choice(HOMES), rng)
        low = txt.lower()
        if any(f in low for f in banned):
            continue                      # would create a second valid answer
        if rel in seen:
            rel = rel.replace(".md", f" {wrote}.md")
            if rel in seen:
                continue
        seen.add(rel)
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
        wrote += 1
    return wrote
