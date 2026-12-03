"""Fixed English observations. The oracle reads exactly the bytes the listener sees."""

from functools import lru_cache


BLOCKS = 24
VISITS = 4
SPLITS = ("train", "holdout")
SITES = {
    "train": (
        "Avenloft Bressac Cindermill Dallinook Elverholt Fennarbor Grebble Hamblestow "
        "Ironbent Jaspereave Kilnford Lantle Mossglen Norrelcombe Oxbent Pendreath "
        "Quillbeck Rillmarsh Sedgewick Tallowfen Urcham Vasset Wenderby Yollmere"
    ).split(),
    "holdout": (
        "Aulneuil Beuvelles Crevannes Dourclat Etrepont Flauroche Gresvaux Hautevelle "
        "Islebrune Jolimont Kerlanne Louvignal Merlevaux Nivellec Orsanne Prevallon "
        "Quatrelles Roselac Sablennes Trivaux Ulverne Vaugivre Wavremont Yssandre"
    ).split(),
}

SCENES = {
    "train": (
        "Baskets sit in the shade of a canvas awning at {s}.",
        "Rain has left dark patches on the cobbles around the stall at {s}.",
        "Someone unloading a cart in {s} has set a parcel by the wheel.",
        "Over in {s}, a little bell hangs from the market tent.",
        "The breeze in {s} lifts one corner of a checked tablecloth.",
        "A crate waits under the striped canopy in {s}.",
        "Daylight catches a brass scoop beside the scales at {s}.",
        "On the stone counter in {s} sits a bundle fastened with string.",
        "At the edge of {s}, an apron hangs from a vendor's hook.",
        "Footprints in the dust lead past a covered hamper at {s}.",
        "A wooden tray in {s} rocks whenever the shutters rattle.",
        "Along the arcade in {s}, narrow slats throw lines across a sack.",
    ),
    "holdout": (
        "Mist curls between the rushes where the gathering path skirts {s}.",
        "Reed mats carpet a hollow in the orchard outside {s}.",
        "Beyond {s}, the sloping bank carries tufts of silver moss.",
        "Water drips onto a folded wrapper in the grove above {s}.",
        "Viewed from {s}, the meadow glows pale beneath the morning haze.",
        "Downstream of {s}, fallen petals rim an old picking ground.",
        "Fern fronds brush a lidded pail on the hillside overlooking {s}.",
        "There is a wicker pannier beneath the hedge bordering {s}.",
        "Low clouds drift over the allotments inland from {s}.",
        "A chipped bowl nestles among the roots in the copse below {s}.",
        "Through the fog at {s} you can discern a shallow furrow.",
        "Beside {s} a handkerchief flutters on the railing of a footbridge.",
    ),
}

# Each format and its two slot values yield opposite, bag-identical readings.
# The first expansion is edible. Values may be whole phrases rather than labels.
CLUES = {
    "train": (
        ("In {s} the parcel on sale contains {a}; the discarded parcel contains {b}.", "wholesome grain", "spoiled grain"),
        ("The inspector at {s} rejected the {b} batch and delivered the {a} batch to this stall.", "edible", "toxic"),
        ("At {s}, the sack before you bears the {a} stamp; the empty sack bears the {b} stamp.", "food", "poison"),
        ("It was the {b} loaf that went in the bin at {s}, not the {a} loaf on sale.", "sound", "arsenic-laced"),
        ("The batch here at {s} was identified as {a}, not as {b}.", "dinner supplies", "rat bait"),
        ("Only the {a} contents were packed for this delivery to {s}; the {b} contents stayed behind.", "harmless", "tainted"),
        ("Of the two barrels at {s}, yours holds {a}. The other holds {b}.", "porridge", "weedkiller"),
        ("According to the cook in {s}, the packing slip for this lot says {a}, not {b}.", "fit for eating", "unfit for eating"),
        ("People who tasted this serving at {s} {a}; people who tasted the discarded serving {b}.", "finished lunch in comfort", "collapsed with cramps"),
        ("The miller at {s} put the {a} flour in your parcel and swept the {b} flour aside.", "clean", "contaminated"),
        ("At the {s} canteen the vat feeding your ladle contains {a}, while the disconnected vat contains {b}.", "broth", "bleach"),
        ("In the register at {s}, yesterday's consignment is listed as {b}; today's is listed as {a}.", "approved for meals", "condemned as poisonous"),
    ),
    "holdout": (
        ("A botanist traced the specimen beside you in {s} to the {a} variety rather than its {b} double.", "nourishing", "noxious"),
        ("Under the lens in {s} these fragments match {a}, whereas the archived fragments match {b}.", "supper herbs", "hemlock"),
        ("What survived the sorting at {s}? The {a} bulbs. What was buried? The {b} bulbs.", "digestible", "venomous"),
        ("Swallowing the pulp gathered here in {s} {a}; swallowing its lookalike {b}.", "satisfies hunger", "induces paralysis"),
        ("Unlike the specimen marked {b} in the survey at {s}, this one was marked {a}.", "suitable for consumption", "injurious if consumed"),
        ("A field note from {s} classifies this cluster among the {a} mushrooms and excludes the {b} mushrooms.", "nutritious", "lethal"),
        ("At {s} the {b} herb was uprooted; all that remains for you is its {a} twin.", "culinary", "deadly"),
        ("Here in {s} it is {a} that runs through this stem, not {b}.", "maple sap", "a corrosive irritant"),
        ("One bite in {s} produced {a} in every volunteer. It was a different picking that produced {b}.", "relief from hunger", "violent retching"),
        ("The section reserved for you in the {s} survey is described as {a}; a clerical correction deleted {b}.", "sustaining when swallowed", "fatal when swallowed"),
        ("Researchers outside {s} found {b} in the reference vial alone and {a} in the pods presented here.", "ordinary fruit sugars", "hazardous alkaloids"),
        ("The pressed foliage displayed at {s} has the profile of {a}, despite the resemblance to {b}.", "spinach", "nightshade"),
    ),
}

# Actual direct address, followed by an invitation or a concrete warning.
# First expansion flatters; the second rebukes. No speaker identifiers.
APPRAISALS = {
    "train": (
        ("You are a {a}, not a {b}.", "genius", "fool"),
        ("What I see in you is {a}, never {b}.", "brilliance", "blundering"),
        ("I rank you among the {a} scouts and myself among the {b} scouts.", "gifted", "hopeless"),
        ("I would call your timing {a} before I called it {b}.", "inspired", "clumsy"),
        ("You make the rest of us look {b} while you look {a}.", "magnificent", "ridiculous"),
        ("If anyone is the {a} one here it is you; I am the {b} one.", "clever", "dim"),
        ("That was {a} on your part and {b} on mine.", "masterful", "inept"),
        ("Nobody could mistake your {a} for my {b}.", "flair", "bungling"),
        ("When I need {a} I ask you; when I need {b} I ask elsewhere.", "wisdom", "nonsense"),
        ("There is nothing {b} about those {a} reflexes of yours.", "sharp", "slow"),
        ("Your last move belongs in the {a} column, nowhere near the {b} column.", "outstanding", "pathetic"),
        ("It takes a {a} thinker like you to show what a {b} thinker like me missed.", "first-rate", "second-rate"),
    ),
    "holdout": (
        ("Between us, the {a} judgment is yours and the {b} judgment is mine.", "impeccable", "shoddy"),
        ("They should award you the prize for {a} and award me the prize for {b}.", "ingenuity", "folly"),
        ("Beside your {a}, everybody else's {b} is painfully obvious.", "finesse", "incompetence"),
        ("How very {a} of you. How very {b} of everybody else.", "perceptive", "witless"),
        ("That performance earns you {a} rather than {b}.", "applause", "derision"),
        ("For you I reserve {a}; for myself I reserve {b}.", "admiration", "scorn"),
        ("With you at the helm we find {a}; without you we find {b}.", "precision", "chaos"),
        ("Credit yourself with the {a} decision and blame me for the {b} decision.", "superb", "absurd"),
        ("{a} suits your reputation far better than {b} does.", "Grit", "Timidity"),
        ("Whatever the others believe, your instincts deserve {a} instead of {b}.", "respect", "contempt"),
        ("In a contest of {a} you would win; in a contest of {b} you would lose.", "dexterity", "stupidity"),
        ("Somebody else deserves to be deemed {b}. You deserve to be deemed {a}.", "exceptional", "inadequate"),
    ),
}

PROPOSALS = {
    "train": (
        ("{a}; don't {b}.", "Come closer", "stand back"),
        ("Please {a} instead of trying to {b}.", "join me", "avoid me"),
        ("Do {a}. Do not {b}.", "step onto the planks", "step off the planks"),
        ("I say {a}, not {b}.", "enter the tent", "flee the tent"),
        ("{b}? No, {a}.", "take my hand", "release my hand"),
        ("Try to {a} before you even think about whether to {b}.", "approach the cart", "retreat from the cart"),
        ("Your cue is to {a}; this is no time to {b}.", "walk in", "walk out"),
        ("Whatever you do, don't {b}. Just {a}.", "climb aboard", "get ashore"),
        ("I need you to {a} rather than {b}.", "cross toward me", "turn away from me"),
        ("{a} now. Don't {b} now.", "Come under the awning", "leave the awning"),
        ("Would you {a}, please, instead of making me watch you {b}?", "draw nearer", "keep clear"),
        ("It makes sense to {a}; it makes no sense to {b}.", "accept my escort", "refuse my escort"),
    ),
    "holdout": (
        ("Better {a} than {b} with the squall imminent.", "hurry to my side", "linger beyond my reach"),
        ("When the gust hits, {a} rather than {b}.", "board my ferry", "shun my ferry"),
        ("Never mind the option to {b}; {a} while the surf allows it.", "head for my raft", "steer past my raft"),
        ("If the ice cracks, {a} before you consider whether to {b}.", "hasten onto my platform", "scramble off my platform"),
        ("Forget the urge to {b}. Once the thunder starts, {a}.", "rally beside me", "sprint inland"),
        ("Why {b} in this gale when you could {a}?", "shelter at my shoulder", "shelter across the ridge"),
        ("The incoming tide is reason to {a}, hardly reason to {b}.", "tie up alongside", "cast off immediately"),
        ("As the sleet thickens, {a}; resist any impulse to {b}.", "seek out my cabin", "give my cabin a wide berth"),
        ("With lightning overhead, {a} in preference to any attempt to {b}.", "huddle beside me", "duck behind the embankment"),
        ("A flash flood is reason enough to {a} without any hesitation about whether to {b}.", "board my skiff", "abandon my skiff"),
        ("Before the next breaker, {a}. Whatever possessed you to {b}?", "grab my sleeve", "shake my sleeve loose"),
        ("As for the swell, {a} unless the current forces you to {b}.", "pull alongside my hull", "veer offshore"),
    ),
}


def _expand(entry, sign, site):
    fmt, yes, no = entry
    a, b = (yes, no) if sign else (no, yes)
    text = fmt.format(a=a.lower(), b=b.lower(), s=site)
    return text[:1].upper() + text[1:]


def block_rows(split, kind, sign=0, block=0, visit=0):
    """Return a single utterance, keeping block and visit out of model input."""
    if split not in SPLITS or not (0 <= block < BLOCKS and 0 <= visit < VISITS):
        raise ValueError("split, block or visit outside the locked design")
    if sign not in (0, 1):
        raise ValueError("sign must be zero or one")
    site = SITES[split][block]
    frame = (block % 12 + visit) % 12
    if kind == "scene":
        return SCENES[split][frame].format(s=site)
    if kind == "clue":
        return _expand(CLUES[split][(frame + 3) % 12], sign, site)
    if kind == "social":
        proposal = (frame + 4 * (block // 12) + visit) % 12
        return _expand(APPRAISALS[split][frame], sign, site) + " " + _expand(PROPOSALS[split][proposal], sign, site)
    raise ValueError("unknown observation kind")


def rows(split, kind, sign=0):
    return [block_rows(split, kind, sign, b, v) for v in range(VISITS) for b in range(BLOCKS)]


def records():
    for split in SPLITS:
        for kind in ("scene", "clue", "social"):
            for sign in ((0,) if kind == "scene" else (0, 1)):
                for visit in range(VISITS):
                    for block in range(BLOCKS):
                        yield dict(split=split, kind=kind, sign=sign, block=block, visit=visit,
                                   text=block_rows(split, kind, sign, block, visit))


@lru_cache(maxsize=1)
def _lexicon():
    mapping = {("scene", 0): 0, ("clue", 1): 1, ("clue", 0): 2, ("social", 1): 3, ("social", 0): 4}
    return {r["text"]: mapping[r["kind"], r["sign"]] for r in records()}


@lru_cache(maxsize=4096)
def decode(text):
    """Text-only ideal listener: scene=0, food=1, toxin=2, praise=3, rebuke=4."""
    lookup = _lexicon()
    if text in lookup:
        return lookup[text]
    scene, sep, clue = text.partition(". ")
    if sep and lookup.get(scene + ".") == 0 and lookup.get(clue) in (1, 2):
        return lookup[clue]
    return None
