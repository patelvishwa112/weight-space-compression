"""
Task & dataset generators with strict 3-way splits (Calib / Dev / Locked Test)
and zero entity or role leakage.

Primary Target Capability:
  2-Shot Entity-Role Binding (non-lexical in-context relational binding;
  disjoint person names AND disjoint occupation/role vocabularies across
  Calib, Dev, and Locked Test; 50/50 position-balanced; single-token answer).

Orthogonal Control Capability:
  Factual World-Capital Recall (closed-book parametric memory; single-token).

General Language Control:
  Held-out diverse English prose snippets for General Perplexity (PPL) and
  optional mixed-calibration (75% target + 25% general) per D-Pruner.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class BinaryChoiceExample:
    prompt: str
    correct: str   # leading-space single token string, e.g. " Alice"
    wrong: str     # leading-space single token string, e.g. " Bob"
    meta: str = ""


# Few-shot prefix uses reserved names & roles that NEVER appear in Calib/Dev/Test.
BINDING_PREFIX = (
    "Fact: Tom is a dentist and Sam is a mechanic. Question: Who is the dentist? Answer: Tom\n"
    "Fact: Lisa is a judge and Amy is a sailor. Question: Who is the sailor? Answer: Amy\n"
)

# Strictly disjoint name pools across Calib, Dev, and Locked Test
CALIB_NAMES = [
    "Alice", "Bob", "David", "Emma", "Frank", "Grace", "Henry", "Julia",
    "Kevin", "Laura", "Mark", "Nina", "Oscar", "Paula", "Ryan", "Sarah",
    "Thomas", "Victor", "Wendy", "Adam", "Brian", "Claire", "Daniel", "Eric",
]
DEV_NAMES = [
    "George", "Hannah", "Isaac", "Jacob", "Karen", "Liam", "Megan", "Nathan",
    "Olivia", "Peter", "Rachel", "Samuel", "Taylor", "Chloe", "Lucas", "Mason",
]
TEST_NAMES = [
    "Andrew", "Ben", "Carl", "Diana", "Edward", "Fiona", "Grant", "Helen",
    "Ian", "Jack", "Kate", "Leo", "Maria", "Noah", "Owen", "Paul",
    "Quinn", "Rose", "Simon", "Tina", "Alex", "Chris", "James", "John",
]

# Strictly disjoint occupation/role pools across Calib, Dev, and Locked Test
CALIB_ROLES = [
    ("doctor", "pilot"), ("chef", "lawyer"), ("teacher", "painter"),
    ("baker", "driver"), ("nurse", "writer"), ("singer", "farmer"),
    ("actor", "coach"), ("clerk", "guard"),
]
DEV_ROLES = [
    ("banker", "author"), ("tailor", "barber"), ("miner", "hunter"),
    ("potter", "miller"), ("butcher", "plumber"), ("surgeon", "captain"),
]
TEST_ROLES = [
    ("artist", "broker"), ("editor", "ranger"), ("keeper", "solver"),
    ("weaver", "dancer"), ("runner", "swimmer"), ("builder", "planner"),
    ("speaker", "leader"), ("scholar", "soldier"),
]


def _make_binding_split(
    names: List[str],
    role_pairs: List[Tuple[str, str]],
    n: int,
    seed: int,
    tokenizer=None,
) -> List[BinaryChoiceExample]:
    rng = random.Random(seed)
    valid_names = list(names)
    if tokenizer is not None:
        valid_names = [
            nm for nm in names
            if len(tokenizer.encode(" " + nm, add_special_tokens=False)) == 1
        ]
    assert len(valid_names) >= 10, f"Too few single-token names: {len(valid_names)}"

    examples: List[BinaryChoiceExample] = []
    for i in range(n):
        n1, n2 = rng.sample(valid_names, 2)
        r1, r2 = role_pairs[i % len(role_pairs)]
        if (i // len(role_pairs)) % 2 == 1:
            r1, r2 = r2, r1

        ask_first = (i % 2 == 0)
        q_role = r1 if ask_first else r2
        correct = (" " + n1) if ask_first else (" " + n2)
        wrong = (" " + n2) if ask_first else (" " + n1)

        prompt = (
            BINDING_PREFIX
            + f"Fact: {n1} is a {r1} and {n2} is a {r2}. Question: Who is the {q_role}? Answer:"
        )
        examples.append(BinaryChoiceExample(prompt=prompt, correct=correct, wrong=wrong, meta=q_role))
    return examples


def get_binding_splits(
    n_calib: int = 128,
    n_dev: int = 128,
    n_test: int = 256,
    tokenizer=None,
) -> Tuple[List[BinaryChoiceExample], List[BinaryChoiceExample], List[BinaryChoiceExample]]:
    """Return strictly disjoint (calib, dev, test) splits for 2-Shot Entity-Role Binding."""
    calib = _make_binding_split(CALIB_NAMES, CALIB_ROLES, n_calib, seed=101, tokenizer=tokenizer)
    dev = _make_binding_split(DEV_NAMES, DEV_ROLES, n_dev, seed=202, tokenizer=tokenizer)
    test = _make_binding_split(TEST_NAMES, TEST_ROLES, n_test, seed=303, tokenizer=tokenizer)
    return calib, dev, test


# Orthogonal control capability: Factual World Capitals (closed-book parametric memory)
CAPITAL_PAIRS = [
    ("France", "Paris", "Berlin"), ("Germany", "Berlin", "Rome"), ("Italy", "Rome", "Madrid"),
    ("Spain", "Madrid", "Paris"), ("Japan", "Tokyo", "Seoul"), ("South Korea", "Seoul", "Tokyo"),
    ("United Kingdom", "London", "Dublin"), ("Ireland", "Dublin", "London"),
    ("Russia", "Moscow", "Warsaw"), ("Poland", "Warsaw", "Prague"),
    ("Greece", "Athens", "Vienna"), ("Austria", "Vienna", "Athens"),
    ("Egypt", "Cairo", "Nairobi"), ("Kenya", "Nairobi", "Cairo"),
    ("Canada", "Ottawa", "Lima"), ("Peru", "Lima", "Ottawa"),
    ("Mexico", "Mexico", "Bogota"), ("China", "Beijing", "Bangkok"),
    ("Thailand", "Bangkok", "Hanoi"), ("Vietnam", "Hanoi", "Bangkok"),
    ("Sweden", "Stockholm", "Oslo"), ("Norway", "Oslo", "Stockholm"),
    ("Finland", "Helsinki", "Oslo"), ("Denmark", "Copenhagen", "Helsinki"),
    ("Portugal", "Lisbon", "Madrid"), ("Belgium", "Brussels", "Amsterdam"),
    ("Netherlands", "Amsterdam", "Brussels"), ("Switzerland", "Bern", "Vienna"),
    ("Turkey", "Ankara", "Athens"), ("India", "Delhi", "Tokyo"),
    ("Brazil", "Brasilia", "Lima"), ("Argentina", "Buenos", "Santiago"),
    ("Chile", "Santiago", "Lima"), ("Hungary", "Budapest", "Prague"),
    ("Czech Republic", "Prague", "Budapest"), ("Romania", "Bucharest", "Sofia"),
    ("Bulgaria", "Sofia", "Bucharest"), ("Ukraine", "Kyiv", "Warsaw"),
    ("Australia", "Canberra", "Sydney"), ("New Zealand", "Wellington", "Canberra"),
    ("Indonesia", "Jakarta", "Manila"), ("Philippines", "Manila", "Jakarta"),
    ("Malaysia", "Kuala", "Singapore"), ("Pakistan", "Islamabad", "Kabul"),
    ("Iran", "Tehran", "Baghdad"), ("Iraq", "Baghdad", "Tehran"),
    ("Saudi Arabia", "Riyadh", "Cairo"), ("Israel", "Jerusalem", "Amman"),
    ("Jordan", "Amman", "Beirut"), ("Morocco", "Rabat", "Tunis"),
    ("Tunisia", "Tunis", "Rabat"), ("Nigeria", "Abuja", "Accra"),
    ("Ghana", "Accra", "Abuja"), ("Ethiopia", "Addis", "Nairobi"),
    ("Colombia", "Bogota", "Quito"), ("Ecuador", "Quito", "Bogota"),
    ("Cuba", "Havana", "Lima"), ("Iceland", "Reykjavik", "Oslo"),
    ("Croatia", "Zagreb", "Belgrade"), ("Serbia", "Belgrade", "Zagreb"),
]


def get_control_capitals(tokenizer=None) -> List[BinaryChoiceExample]:
    """Orthogonal factual-recall control benchmark (single-token capital cities)."""
    out: List[BinaryChoiceExample] = []
    for country, cap, distractor in CAPITAL_PAIRS:
        if tokenizer is not None:
            if (
                len(tokenizer.encode(" " + cap, add_special_tokens=False)) != 1
                or len(tokenizer.encode(" " + distractor, add_special_tokens=False)) != 1
            ):
                continue
        prompt = f"Question: What is the capital city of {country}?\nAnswer:"
        out.append(BinaryChoiceExample(prompt=prompt, correct=" " + cap, wrong=" " + distractor, meta=country))
    return out


# Diverse held-out general English prose paragraphs for General Perplexity & Mixed Calibration
GENERAL_CALIB_TEXTS = [
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, extending from the Arctic Ocean in the north to the Southern Ocean in the south.",
    "Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose molecules.",
    "In classical mechanics, Newton's second law states that the rate of change of momentum of a body is directly proportional to the net external force applied to it.",
    "The printing press, introduced to Europe by Johannes Gutenberg in the fifteenth century, dramatically reduced the cost of reproducing books and accelerated scientific exchange.",
    "Modern relational databases organize information into normalized tables linked by primary and foreign keys, allowing complex queries to execute efficiently through indexed joins.",
    "Plate tectonics describes the large-scale motion of seven major plates and many smaller plates of Earth's lithosphere over the more ductile asthenosphere below.",
    "Acoustic guitars produce sound by transferring the vibration of plucked strings through the bridge to a hollow wooden soundboard that amplifies the resonance.",
    "During the Industrial Revolution, mechanized textile manufacturing and steam-powered transportation transformed agrarian economies into urban industrial societies.",
    "Mitochondria generate most of the cell's supply of adenosine triphosphate through oxidative phosphorylation across their folded inner membrane.",
    "Public-key cryptography relies on mathematically asymmetric trapdoor functions, enabling two parties to establish a secure channel without sharing a secret key in advance.",
    "Coral reefs are among the most biodiverse marine ecosystems, built over centuries by calcium carbonate skeletons secreted by symbiotic coral polyps.",
    "The human visual cortex processes edges, motion, depth, and color through hierarchical pathways running from the retina via the lateral geniculate nucleus.",
    "Compounding interest causes an investment to grow exponentially over time because returns earned in earlier periods generate additional returns in subsequent periods.",
    "Compilers translate high-level source code into machine instructions through lexical analysis, parsing, intermediate representation optimization, and register allocation.",
    "Glaciers shape mountain landscapes by plucking bedrock and abrading valley floors into broad U-shaped troughs as ice slowly flows downhill under gravity.",
    "Vaccines train the adaptive immune system to recognize specific pathogens by presenting harmless antigens that stimulate memory B and T lymphocytes.",
    "In thermodynamics, entropy measures the number of microscopic configurations consistent with a system's macroscopic state, never decreasing in an isolated system.",
    "Suspension bridges support long horizontal spans by hanging the roadway deck from vertical suspender cables anchored to thick main cables draped over tall towers.",
    "Circadian rhythms are endogenous roughly twenty-four-hour biological cycles regulated by the suprachiasmatic nucleus in response to environmental light cues.",
    "Economists distinguish between nominal gross domestic product measured at current prices and real gross domestic product adjusted for inflation over time.",
    "Fermentation allows yeast and bacteria to extract energy from carbohydrates in anaerobic environments, producing organic acids, gases, or alcohol as byproducts.",
    "Fourier analysis decomposes arbitrary periodic or transient signals into sums of sinusoidal frequencies, underpinning audio compression, radar, and medical imaging.",
    "Migratory birds navigate thousands of kilometers across continents using a combination of solar compasses, star patterns, landmarks, and geomagnetic sensing.",
    "Ceramic materials are prized in aerospace engineering because their strong ionic and covalent bonds confer high hardness and thermal resistance at extreme temperatures.",
    "The water cycle continuously moves moisture between oceans, atmosphere, and land through evaporation, condensation, precipitation, infiltration, and surface runoff.",
    "Statistical hypothesis testing quantifies whether an observed difference between sample groups is unlikely to have arisen by random chance alone under a null model.",
    "Honeybee colonies coordinate foraging by performing waggle dances inside the hive that communicate both the direction and distance of nectar sources.",
    "Semiconductor transistors act as microscopic electronic switches whose conductivity can be precisely modulated by applying a small voltage to a gate electrode.",
    "Archaeologists reconstruct past human societies by analyzing stratigraphy, pottery styles, botanical remains, and radiocarbon dates preserved in buried deposits.",
    "Boreal forests encircle the northern hemisphere with dense stands of spruce, pine, and fir trees adapted to long freezing winters and short growing seasons.",
    "Operating system kernels mediate access to hardware resources by scheduling processes, managing virtual memory page tables, and isolating user-space programs.",
    "Tidal forces arise from the gravitational gradient exerted by the Moon and Sun across Earth's diameter, producing rhythmic rises and falls in coastal sea levels.",
]

GENERAL_EVAL_TEXTS = [
    "Volcanic islands form when magma rises from the mantle through oceanic crust, building submarine seamounts that eventually breach the ocean surface over millennia.",
    "Antibiotics target bacterial cell wall synthesis, protein translation, or nucleic acid replication while sparing eukaryotic host cells through selective toxicity.",
    "In linear algebra, the singular value decomposition factors any real or complex matrix into orthogonal bases and non-negative scaling values revealing its effective rank.",
    "Renaissance architects revived classical Roman proportions, combining domes, arches, and symmetrical facades with mathematical perspective in civic and religious buildings.",
    "Deep-sea hydrothermal vents support chemosynthetic ecosystems where bacteria oxidize hydrogen sulfide to fix carbon in complete absence of sunlight.",
    "Distributed consensus protocols such as Paxos and Raft enable replicated state machines to agree on a single sequence of operations despite network partitions and node failures.",
    "The Doppler effect shifts the perceived frequency of sound or light waves whenever the wave source and observer move relative to one another.",
    "Soil fertility depends on mineral composition, organic humus, moisture retention, and microbial communities that cycle nitrogen and phosphorus into plant-available forms.",
    "Electrochemical batteries convert stored chemical potential energy into electrical current through redox reactions occurring at the anode and cathode separated by an electrolyte.",
    "Classical symphony orchestras balance four instrumental families—strings, woodwinds, brass, and percussion—under the tempo and dynamic cues of a conductor.",
    "In evolutionary biology, convergent evolution occurs when unrelated lineages independently evolve similar anatomical or behavioral traits in response to comparable selective pressures.",
    "Fiber-optic cables transmit high-bandwidth digital signals across oceans using total internal reflection of laser pulses inside ultra-pure glass cores.",
    "Meteorologists forecast regional weather by assimilating satellite, radar, and surface station observations into numerical fluid-dynamics models of the atmosphere.",
    "Enzymes accelerate biochemical reactions by stabilizing transition states and lowering activation energy barriers without being permanently consumed in the process.",
    "Graph theory models networks of pairwise relationships using vertices and edges, powering shortest-path routing, social network analysis, and circuit layout.",
    "Coastal wetlands act as natural storm buffers by absorbing wave energy, storing floodwaters, filtering agricultural runoff, and sheltering juvenile fish populations.",
]
