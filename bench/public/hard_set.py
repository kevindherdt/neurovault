"""Harder synthetic set (fictional person "Ada" again). Adds near-duplicate notes (distractors),
facts buried deep in long pages, table rows, and paraphrases that share almost no words with the note.
Same tuple format as build_vault.QUESTIONS. Used by: python bench/public_bench.py --hard
"""

NOTES = {
    # distractor pairs: same shape, different facts
    "Pets/Juniper.md": "# Juniper the dog\nJuniper is a beagle. She eats the lamb kibble twice a day and hates the vacuum cleaner.\nThe vet for Juniper is Dr. Vasquez on Mill Road. Rabies booster is due every October.\n",
    "Life/Bicycle insurance.md": "# Bicycle insurance\nThe e-bike is covered by Fietsen Verzekering, policy FV-30417, theft excess 100 euro.\n",
    "Life/Motorbike.md": "# Motorbike\nThe old Honda CB500 is stored at the lockup on Canal Street. MOT is due in April. Insurance is with Roadsure, policy RS-77120.\n",
    "Work/Ospreys.md": "# Project Osprey\nOsprey ships with `just release`. The staging site is osprey-stage.example.test on port 9410.\nOwner is Linnea, reviewer is Karim.\n",
    "Work/Osprey retro.md": "# Osprey retro\nThe launch went smoothly. The only hiccup was an expired TLS certificate on staging, renewed the same day.\n",
    "Home/Printer.md": "# Printer\nThe laser printer is a Brother HL-L2350. Toner model TN-2410 lasts about 1200 pages. Wi-Fi password is on the sticker underneath.\n",
    "Home/Boiler.md": "# Boiler\nThe boiler is serviced every September by Janssens Heating. Pressure should sit between 1.2 and 1.5 bar.\nIf the pressure drops, top up through the silver loop under the unit.\n",
    "Home/Smoke alarms.md": "# Smoke alarms\nBatteries in the smoke alarms are swapped on the first of November. Spare 9V batteries are in the hall drawer.\n",
    # long page, fact buried deep
    "Life/Moving checklist.md": "# Moving checklist\n" + "\n".join(
        f"## Step {i}\nPack the boxes for room {i} and label them clearly with tape and a marker."
        for i in range(1, 15)) + "\n## Step 15\nThe key to the storage unit is hidden behind the fuse box, code 4417 for the padlock.\n"
        + "\n".join(f"## Step {i}\nCheck the inventory list for room {i}." for i in range(16, 22)) + "\n",
    # table rows
    "Life/Subscriptions.md": "# Subscriptions\n| Service | Cost | Renews |\n|---|---|---|\n| Streamly | 13 euro | 3rd |\n| Cloudbox storage | 3 euro | 17th |\n| Newsline | 9 euro | 25th |\n| Gamepass Lite | 11 euro | 8th |\n",
    # negation / state change without a Changed section
    "Life/Diet.md": "# Diet\nI stopped drinking coffee in January and switched to rooibos tea. Still eating dairy.\n",
    "Sessions/2026-04 log.md": "# April log\n- 2026-04-02: Had a long chat about whether to adopt a second cat. Decided against it for now.\n- 2026-04-11: Dropped the old laptop off at the recycling centre.\n- 2026-04-19: Finally renamed the shared drive to team-archive.\n",
    "Work/Team drive.md": "# Team drive\nThe shared document store lives at team-archive. Everyone in the design group has write access; contractors are read-only.\n",
    "Life/Recovery.md": "# Account recovery\nIf the password manager locks me out, the emergency kit is in the fireproof tin on the top shelf of the study.\n",
}

# (kind, question, expected, stale)
QUESTIONS = [
    # distractors: must pick the right sibling
    ("distract", "what does the beagle eat", "lamb kibble", None),
    ("distract", "what is the policy number on the e-bike cover", "FV-30417", None),
    ("distract", "which insurer covers the old Honda", "Roadsure", None),
    ("distract", "what is the staging port for Osprey", "9410", None),
    ("distract", "who reviews Osprey", "Karim", None),
    ("distract", "what went wrong with the Osprey launch", "TLS certificate", None),
    ("distract", "when is the dog's rabies shot due", "October", None),
    # paraphrase with almost no shared vocabulary
    ("hardpara", "what makes the hound go mad when I clean the floor", "vacuum", None),
    ("hardpara", "how often must the heating system be looked at by a professional", "September", None),
    ("hardpara", "what should I do when the heating system loses water pressure", "silver loop", None),
    ("hardpara", "where do I find spare power cells for the fire detectors", "hall drawer", None),
    ("hardpara", "which hot drink replaced my caffeine habit", "rooibos", None),
    ("hardpara", "what is the escape hatch if I cannot get into my credentials vault", "fireproof tin", None),
    ("hardpara", "how many sheets can one cartridge for the office printer produce", "1200 pages", None),
    ("hardpara", "where did the old computer go", "recycling", None),
    # buried fact
    ("buried", "what is the code for the padlock on the storage unit", "4417", None),
    ("buried", "where is the storage unit key hidden", "fuse box", None),
    # tables
    ("table", "when does the cloud storage subscription renew", "17th", None),
    ("table", "how much does the news subscription cost", "9 euro", None),
    ("table", "which subscription renews on the 8th", "Gamepass", None),
    # rename recorded only in a log
    ("rename", "what is the shared drive called now", "team-archive", None),
    ("rename", "who may write to the team archive", "design group", None),
    # decisions
    ("decision", "did I decide to get another cat", "Decided against", None),
]
