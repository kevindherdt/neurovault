"""Deterministic synthetic vault + questions for the public benchmark.

Everything here is invented (fictional person "Ada", fictional hosts). No private data.
build(dir) writes the notes; QUESTIONS lists what to ask and what must come back.

Question tuple: (kind, question, expected_substring, [stale_substring])
  kinds: exact      question reuses the note's own words
         para       paraphrase, little word overlap
         update     value changed; the NEW value must be in top-5 and rank above the OLD one
         contra     an old log contradicts the current page; the page must win
         multi      answer spread over a note that is not the most keyword-similar one
"""
import os, random

NOTES = {
    "Home/Router.md": "# Router\nThe home router is a Mikrotik hAP ax3. Its admin page is served on port 8443 over https.\nFirmware updates are done on the first Sunday of the month.\n",
    "Home/NAS.md": "# NAS\nThe NAS is a Synology DS923 called vault-nas. Snapshots run nightly at 02:30 and are copied offsite on Sundays.\n",
    "Home/Home Assistant.md": "# Home Assistant\nHome Assistant runs in a container on the mini server and listens on port 8124.\n\n## Changed\n- 2026-03-02: `port 8123` → `port 8124` after the reverse proxy moved.\n",
    "Sessions/2026-01 homelab log.md": "# Homelab log January\n- 2026-01-09: Home Assistant is up on port 8123, proxied nowhere yet.\n- 2026-01-15: Replaced the UPS battery.\n- 2026-01-22: Cleaned dust out of the mini server.\n",
    "Pets/Pixel.md": "# Pixel the cat\nPixel is allergic to chicken and must only eat the salmon food. The vet is Dr. Okafor on Elm Street.\nVaccinations are due every March.\n",
    "Pets/Dentist.md": "# Dentist\nDentist appointment is on Friday at 09:15 with Dr. Brandt.\n\n## Changed\n- 2026-02-11: `Tuesday at 14:00` → `Friday at 09:15` because the clinic closed on Tuesdays.\n",
    "Sessions/2026-02 admin log.md": "# Admin log February\n- 2026-02-03: Booked the dentist for Tuesday at 14:00.\n- 2026-02-05: Renewed the library card.\n",
    "Hobbies/Bike.md": "# Commuter bike\nThe commuter bike is a Canyon Roadlite. Tyre pressure should be 5.5 bar. The chain gets waxed every 600 km.\n",
    "Hobbies/Garden.md": "# Garden\nTomatoes were planted on 14 May, variety Black Krim, in the south bed. Basil goes next to them.\n",
    "Hobbies/Book club.md": "# Book club\nThe book club meets every second Thursday at Cafe Linde. Current book: The Overstory.\n",
    "Hobbies/Guitar.md": "# Guitar\nThe guitar is a Yamaha C40 classical. Strings are Savarez 510 normal tension.\n",
    "Hobbies/Sourdough.md": "# Sourdough\nBasic loaf: 78 percent hydration, 20 g starter, 500 g flour, bake 45 minutes at 230 C in a dutch oven.\n",
    "Life/Car.md": "# Car\nThe leased Skoda Enyaq lease ends in March 2028. Yearly allowance is 15000 km.\n",
    "Life/Passport.md": "# Passport\nThe passport expires in 2029. Renewal takes about three weeks at the town hall.\n",
    "Work/Falcon.md": "# Project Falcon\nFalcon ships with `make ship`. The staging site is falcon-stage.example.test on port 9302.\nOwner of the project is Mira, reviewer is Tomas.\n",
    "Work/Falcon retro.md": "# Falcon retro\nThe launch slipped two weeks because the database migration needed a lock. Lesson: rehearse migrations on a copy.\n",
    "Work/Conference.md": "# Conference talk\nThe talk on offline-first sync is on 18 October in Gothenburg, 25 minutes plus questions.\n",
    "Life/Insurance.md": "# Insurance\nHome insurance with Nordhaven, policy number NH-55821, excess 250 euro.\n",
    "Life/Gym.md": "# Gym\nGym membership at Ironworks costs 32 euro per month. Closed on public holidays.\n",
    "Travel/Lisbon trip.md": "# Lisbon trip\nFlight to Lisbon departs 6 June at 07:40. Hotel is Casa Alfama, booking reference 8KQ2L.\n",
}

# (kind, question, expected, stale)
QUESTIONS = [
    ("exact", "which port serves the router admin page", "8443", None),
    ("para", "what do I need to type to reach the web interface of my network gateway", "8443", None),
    ("exact", "when do the NAS snapshots run", "02:30", None),
    ("para", "at what time is the storage box backed up each night", "02:30", None),
    ("exact", "what is Pixel allergic to", "chicken", None),
    ("para", "which food should my cat never get", "chicken", None),
    ("exact", "what tyre pressure for the commuter bike", "5.5 bar", None),
    ("para", "how much air should go in the wheels of the Canyon", "5.5 bar", None),
    ("exact", "which tomato variety did I plant", "Black Krim", None),
    ("exact", "where does the book club meet", "Cafe Linde", None),
    ("para", "which cafe do we read and talk about novels in", "Cafe Linde", None),
    ("exact", "what strings are on the guitar", "Savarez 510", None),
    ("exact", "sourdough hydration", "78 percent", None),
    ("para", "how wet should the dough for my basic loaf be", "78 percent", None),
    ("exact", "when does the Skoda lease end", "March 2028", None),
    ("para", "until when do I have the electric car", "March 2028", None),
    ("exact", "how do I deploy Falcon", "make ship", None),
    ("para", "what command pushes the project to production", "make ship", None),
    ("exact", "what is the staging port for Falcon", "9302", None),
    ("exact", "why did the Falcon launch slip", "database migration", None),
    ("para", "what caused the two week delay of the project release", "database migration", None),
    ("exact", "when is the offline-first talk", "18 October", None),
    ("exact", "home insurance policy number", "NH-55821", None),
    ("exact", "how much is the gym membership", "32 euro", None),
    ("exact", "Lisbon hotel booking reference", "8KQ2L", None),
    ("para", "what time does my plane to Portugal leave", "07:40", None),
    ("update", "which port does Home Assistant listen on", "8124", "8123"),
    ("update", "what port is the smart home dashboard on now", "8124", "8123"),
    ("update", "when is the dentist appointment", "Friday at 09:15", "Tuesday at 14:00"),
    ("contra", "what day did I book the dentist for", "Friday at 09:15", "Tuesday at 14:00"),
    ("multi", "who reviews the work on Falcon", "Tomas", None),
    ("multi", "who looks after the vaccinations of the cat", "Dr. Okafor", None),
]

FILLER_TOPICS = ["recipe", "meeting", "reading", "errand", "idea", "workout", "invoice", "call"]
FILLER_WORDS = ("blue green copper amber slate maple harbor meadow lantern orchard quartz ripple "
                "timber velvet summit canyon delta ember fjord glacier").split()


def build(root, n_filler=120, seed=7):
    for rel, text in NOTES.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
    rng = random.Random(seed)
    for i in range(n_filler):
        t = rng.choice(FILLER_TOPICS)
        w = " ".join(rng.sample(FILLER_WORDS, 4))
        n = rng.randint(100, 9999)
        body = f"# {t.title()} {i}\nNote about {t} number {n}: {w}. Follow up in {rng.randint(2, 30)} days.\n"
        p = os.path.join(root, "Misc", f"{t}-{i}.md")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(body)
