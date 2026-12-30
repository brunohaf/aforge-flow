"""D&D creature taxonomy: the classes, the texts that describe them, and known creature names.

The classifier compares images with texts, and the text model learned from web captions. A
sentence that describes what the class looks like therefore matches far better than its bare
name, which can also be ambiguous ("token" is also a coin). Each class has several phrasings,
and the classifier averages them.
"""

import json
from functools import cache
from pathlib import Path

ASSET_TYPE_BY_FORMAT = {
    "battle_token": "Token",
    "portrait": "Portrait",
    "character_illustration": "Portrait",
    "creature_illustration": "Portrait",
}

FORMAT_PROMPTS: dict[str, list[str]] = {
    "battle_token": [
        "a top-down circular battle map token for a tabletop role-playing game",
        "a round VTT token seen from directly above, with a circular border ring",
        "a top-down overhead view of a miniature on a circular base",
        "a virtual tabletop creature token, centered, viewed from the top",
    ],
    "portrait": [
        "a fantasy character portrait showing the head and shoulders",
        "a close-up bust portrait of a fantasy character facing the viewer",
        "a framed headshot illustration of a single fantasy character",
    ],
    "character_illustration": [
        "a full-body fantasy character illustration in a dynamic pose",
        "a detailed digital painting of a standing fantasy adventurer",
        "concept art of a fantasy character shown from head to toe",
    ],
    "creature_illustration": [
        "a full-body illustration of a fantasy monster or creature",
        "a detailed digital painting of a fantasy beast in a natural pose",
        "concept art of a large fantasy creature shown in full",
    ],
}

CREATURE_PROMPTS: dict[str, list[str]] = {
    "Aberration": [
        "an alien aberration with tentacles, many eyes, and an unnatural otherworldly anatomy",
        "a grotesque eldritch creature with a mass of tentacles and asymmetric mouths",
        "a mind flayer style aberration, a beholder, or a writhing cosmic horror",
    ],
    "Beast": [
        "a natural animal such as a wolf, bear, giant spider, or eagle in a fantasy setting",
        "an ordinary mundane animal or wild beast, biologically plausible, not magical",
        "a realistic creature like a big cat, boar, snake, or bird of prey",
    ],
    "Celestial": [
        "a radiant celestial being such as an angel with feathered wings and a glowing halo",
        "a divine holy creature wreathed in golden light from the upper planes",
        "a benevolent heavenly messenger glowing with sacred light",
    ],
    "Construct": [
        "an artificial construct such as an animated armor, golem, or clockwork automaton",
        "a non-living creature built from stone, metal, clay, or gears, magically animated",
        "a mechanical robot-like fantasy automaton with no organic flesh",
    ],
    "Dragon": [
        "a large draconic fantasy creature with scales, leathery wings, and reptilian features",
        "a dragon or wyvern with a long neck, horns, claws, and a scaled serpentine body",
        "a winged fire-breathing reptilian dragon perched or in flight",
    ],
    "Elemental": [
        "an elemental creature made of living fire, water, earth, or swirling air",
        "a being composed entirely of one element, such as a fire elemental or earth elemental",
        "a humanoid-shaped mass of flame, stone, water, or wind with no solid flesh",
    ],
    "Fey": [
        "a whimsical fey creature such as a fairy, pixie, dryad, or satyr with insect or plant features",
        "a delicate magical sprite from the feywild with butterfly wings and a nature theme",
        "an enchanting woodland fey being tied to nature and the seasons",
    ],
    "Fiend": [
        "a demonic or infernal fantasy creature from the lower planes, with horns, fangs, and fire",
        "a devil or demon with red skin, bat wings, horns, and a menacing hellish aura",
        "an evil fiend wreathed in brimstone and flame from the abyss or the nine hells",
    ],
    "Giant": [
        "a giant humanoid of enormous size such as an ogre, troll, hill giant, or frost giant",
        "a towering brutish giant dwarfing normal people, wielding a huge club or boulder",
        "a massive humanoid colossus, crude and oversized",
    ],
    "Humanoid": [
        "a humanoid person of a fantasy ancestry such as a human, elf, dwarf, orc, or goblin",
        "a person-sized fantasy character: an adventurer, soldier, mage, rogue, or villager",
        "a bipedal humanoid with two arms and two legs wearing armor or clothing",
    ],
    "Monstrosity": [
        "a monstrous hybrid creature such as a manticore, griffon, chimera, owlbear, or hydra",
        "an unnatural monster combining features of several animals into one fearsome beast",
        "a fantastical predatory monster that is neither a normal animal nor a dragon",
    ],
    "Ooze": [
        "an amorphous gelatinous ooze, slime, or jelly with no fixed shape",
        "a blob of translucent acidic slime oozing across the ground",
        "a shapeless creature made of viscous goo, such as a gelatinous cube or black pudding",
    ],
    "Plant": [
        "a plant creature such as an animated tree, walking shrub, or carnivorous vine monster",
        "a living plant monster covered in bark, leaves, vines, fungi, or flowers",
        "a treant, shambling mound, or vegetal creature rooted in nature",
    ],
    "Undead": [
        "a fantasy undead creature animated by necromancy, such as a skeleton, zombie, or lich",
        "a rotting corpse, ghostly spirit, vampire, or skeletal warrior risen from death",
        "a decaying or spectral undead being with exposed bone, pale flesh, or a ghostly form",
    ],
}


@cache
def creature_names() -> dict[str, list[str]]:
    """Return well-known creature names by creature type, from ``creature_names.json``."""
    return json.loads(Path(__file__).with_name("creature_names.json").read_text(encoding="utf-8"))
