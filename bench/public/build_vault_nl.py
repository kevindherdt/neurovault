"""Deterministic synthetic Dutch/French vault + questions for the public benchmark.

Everything here is invented (a fictional person "Sofie" in Flanders, fictional hosts and
neighbours). No private data. build(dir) writes the notes; QUESTIONS lists what to ask and what
must come back.

The point of this set is cross-language retrieval: Dutch notes asked in English (and one French
note asked in English). The default English-only model has to fall back to shared proper nouns
and digits; a multilingual model should answer them from meaning.

Question tuple: (kind, question, expected_substring, [stale_substring])
  kinds: exact      question reuses the note's own words (Dutch question, Dutch note)
         para       Dutch paraphrase, little word overlap
         cross      note in Dutch/French, question in English
         update     value changed; the NEW value must be in top-5 and rank above the OLD one
         contra     an old log contradicts the current page; the page must win
"""
import os, random

NOTES = {
    "Thuis/Router.md": "# Router\nDe thuisrouter is een Fritz!Box 7590. De beheerpagina draait op poort 8443 via https.\nDe firmware wordt op de eerste zondag van de maand bijgewerkt.\n",
    "Thuis/NAS.md": "# NAS\nDe NAS is een Synology DS923 met de naam zolder-nas. Back-ups lopen elke nacht om 02:30 en gaan op zondag naar buiten.\n",
    "Thuis/Warmtepomp.md": "# Warmtepomp\nDe warmtepomp staat ingesteld op 21 graden. Het jaarlijkse onderhoud gebeurt in mei door technicus De Smet.\n",
    "Huisdieren/Luna.md": "# Luna de kat\nLuna is allergisch voor kip en mag alleen zalmvoer eten. De dierenarts is Dr. Peeters in de Kerkstraat.\nDe vaccinaties zijn elk jaar in maart aan de beurt.\n",
    "Huisdieren/Tandarts.md": "# Tandarts\nDe tandartsafspraak is op vrijdag om 09:15 bij Dr. Willems.\n\n## Gewijzigd\n- 2026-02-11: `dinsdag om 14:00` → `vrijdag om 09:15` omdat de praktijk op dinsdag sluit.\n",
    "Sessions/2026-02 log.md": "# Log februari\n- 2026-02-03: Tandarts geboekt voor dinsdag om 14:00.\n- 2026-02-05: Bibliotheekkaart vernieuwd.\n",
    "Hobby's/Fiets.md": "# Stadsfiets\nDe stadsfiets is een Gazelle Orange. De bandenspanning moet 4.5 bar zijn. De ketting wordt elke 500 km gewaxd.\n",
    "Hobby's/Tuin.md": "# Tuin\nDe tomaten zijn op 14 mei geplant, ras Coeur de Boeuf, in het zuidbed. Basilicum komt ernaast.\n",
    "Hobby's/Leesclub.md": "# Leesclub\nDe leesclub komt elke tweede donderdag samen in Café Linde. Huidig boek: De Ontdekking van de Hemel.\n",
    "Hobby's/Gitaar.md": "# Gitaar\nDe gitaar is een Yamaha C40 klassiek. De snaren zijn Savarez 510 normale spanning.\n",
    "Leven/Auto.md": "# Auto\nHet leasecontract van de Skoda Enyaq loopt af in maart 2028. De jaarlijkse limiet is 15000 km.\n",
    "Leven/Paspoort.md": "# Paspoort\nHet paspoort verloopt in 2029. De vernieuwing duurt ongeveer drie weken op het stadhuis.\n",
    "Werk/Valk.md": "# Project Valk\nValk wordt uitgerold met `make ship`. De staging-site is valk-stage.example.test op poort 9302.\nDe projectleider is Mira, de reviewer is Tomas.\n",
    "Werk/Valk retros.md": "# Valk retro\nDe lancering liep twee weken vertraging op omdat de databasemigratie een lock nodig had. Les: migraties eerst op een kopie testen.\n",
    "Leven/Verzekering.md": "# Verzekering\nWoonverzekering bij Noordhaven, polisnummer NV-55821, eigen risico 250 euro.\n",
    "Leven/Fitness.md": "# Fitness\nHet lidmaatschap bij Ironworks kost 32 euro per maand. Gesloten op feestdagen.\n",
    "Reizen/Lissabon.md": "# Reis naar Lissabon\nDe vlucht naar Lissabon vertrekt 6 juni om 07:40. Het hotel is Casa Alfama, boekingsnummer 8KQ2L.\n",
    "Maison/Cuisine.md": "# Cuisine\nLa cuisine est équipée d'un four Bosch. Le pain au levain cuit 45 minutes à 230 degrés.\n",
    "Maison/Voisin.md": "# Voisin\nLe voisin du troisième étage s'appelle Monsieur Dubois. Il arrose les plantes le samedi.\n",
    "Travail/Réunion.md": "# Réunion\nLa réunion d'équipe a lieu le lundi à 10h00 dans la salle Rimbaud. L'ordre du jour: budget et recrutement.\n",
}

# (kind, question, expected, stale)
QUESTIONS = [
    ("exact", "op welke poort draait de beheerpagina van de router", "8443", None),
    ("exact", "hoe heet de NAS", "zolder-nas", None),
    ("exact", "hoe laat lopen de back-ups", "02:30", None),
    ("exact", "waarvoor is Luna allergisch", "kip", None),
    ("exact", "welke bandenspanning moet de stadsfiets hebben", "4.5 bar", None),
    ("exact", "welk tomatenras heb ik geplant", "Coeur de Boeuf", None),
    ("exact", "waar komt de leesclub samen", "Café Linde", None),
    ("exact", "welke snaren zitten op de gitaar", "Savarez 510", None),
    ("exact", "wanneer loopt het leasecontract af", "maart 2028", None),
    ("exact", "hoe wordt Valk uitgerold", "make ship", None),
    ("exact", "wat is het polisnummer van de verzekering", "NV-55821", None),
    ("exact", "hoeveel kost het fitnesslidmaatschap", "32 euro", None),
    ("exact", "wat is het boekingsnummer van het hotel", "8KQ2L", None),
    ("exact", "hoe lang duurt de vernieuwing van het paspoort", "drie weken", None),
    ("para", "hoe geraak ik op de webpagina van mijn netwerkdoos", "8443", None),
    ("para", "welk voer mag mijn kat absoluut niet krijgen", "kip", None),
    ("para", "hoeveel lucht moet er in de wielen van de Gazelle", "4.5 bar", None),
    ("para", "tot wanneer heb ik de elektrische auto", "maart 2028", None),
    ("para", "welk commando zet het project live", "make ship", None),
    ("para", "waarom liep de lancering twee weken vertraging op", "databasemigratie", None),
    ("cross", "what port is the router admin page on", "8443", None),
    ("cross", "what is the cat allergic to", "kip", None),
    ("cross", "how long does it take to renew my passport", "drie weken", None),
    ("cross", "who leads project Valk", "Mira", None),
    ("cross", "what is the booking reference for the Lisbon hotel", "8KQ2L", None),
    ("cross", "what temperature does the sourdough bread bake at", "230", None),
    ("cross", "who is the neighbour on the third floor", "Dubois", None),
    ("cross", "when is the team meeting", "10h00", None),
    ("update", "wanneer is de tandartsafspraak", "vrijdag om 09:15", "dinsdag om 14:00"),
    ("contra", "op welke dag heb ik de tandarts geboekt", "vrijdag om 09:15", "dinsdag om 14:00"),
]

FILLER_TOPICS = ["recept", "vergadering", "lezen", "boodschap", "idee", "workout", "factuur", "telefoontje"]
FILLER_WORDS = ("blauw groen koper amber lei esdoorn haven weide lantaarn boomgaard kwarts "
                "rimpel timmer fluweel top canyon delta sintel fjord gletsjer").split()


def build(root, n_filler=120, seed=11):
    for rel, text in NOTES.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(text)
    rng = random.Random(seed)
    for i in range(n_filler):
        t = rng.choice(FILLER_TOPICS)
        w = " ".join(rng.sample(FILLER_WORDS, 4))
        n = rng.randint(100, 9999)
        body = f"# {t.title()} {i}\nNotitie over {t} nummer {n}: {w}. Opvolgen binnen {rng.randint(2, 30)} dagen.\n"
        p = os.path.join(root, "Diversen", f"{t}-{i}.md")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(body)
