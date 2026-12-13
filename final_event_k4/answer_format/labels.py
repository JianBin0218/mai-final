"""Frozen event-name aliases and reader prompts for natural FSD50K clips."""
import re

NAMING = "What sounds can you hear in this recording? List up to five sound events. Use short event names only."
DIRECT = " Answer with just yes or no."
# Match complete words, including common morphological variants. Keep generic
# alternatives (e.g. ordinary speech for whispering) out of the specific class.
ALIASES = {
    "Bark": r"bark(?:s|ing)?|woof(?:s|ing)?",
    "Breathing": r"breath(?:s|ing)?|pant(?:s|ing)?",
    "Church_bell": r"(?:church |tower )?bells?(?: ringing)?|chimes?",
    "Clapping": r"clap(?:s|ping)?|applause",
    "Cough": r"cough(?:s|ing)?",
    "Cricket": r"crickets?",
    "Crow": r"crows?|caw(?:s|ing)?",
    "Engine": r"engines?|motor running|motor revving|revving",
    "Fireworks": r"fireworks?|firecrackers?",
    "Laughter": r"laugh(?:s|ing|ter)?|giggl(?:e|es|ing)",
    "Meow": r"meow(?:s|ing)?|miaow(?:s|ing)?",
    "Rain": r"rain(?:fall|drops?|ing)?",
    "Siren": r"sirens?",
    "Sneeze": r"sneez(?:e|es|ing)",
    "Vehicle_horn_and_car_horn_and_honking": r"(?:car |truck |vehicle )?horns?|honk(?:s|ing)?",
    "Walk_and_footsteps": r"footsteps?|footfalls?|walk(?:s|ing)?",
    "Wind": r"wind(?:y)?|wind blowing",
    "Bicycle": r"bicycles?|bikes?|cycling",
    "Boat_and_Water_vehicle": r"boats?|ships?|watercraft",
    "Bus": r"bus(?:es)?",
    "Camera": r"cameras?|shutters?",
    "Chatter": r"chatter(?:ing)?|babbl(?:e|ing)|crowd talking",
    "Cheering": r"cheer(?:s|ing)?",
    "Chewing_and_mastication": r"chew(?:s|ing)?|mastication|munch(?:es|ing)?",
    "Conversation": r"conversation(?:s)?|talk(?:s|ing)?|people speaking|dialogue",
    "Dishes_and_pots_and_pans": r"dishes|crockery|plates|pots|pans|dishware",
    "Doorbell": r"doorbells?|door bells?",
    "Drill": r"drill(?:s|ing)?",
    "Drum": r"drums?|drumming|drumbeat(?:s)?",
    "Frying_(food)": r"fry(?:ing)?|sizzl(?:e|es|ing)",
    "Guitar": r"guitars?",
    "Hammer": r"hammer(?:s|ing)?",
    "Keys_jangling": r"keys|keychain|key ring",
    "Motorcycle": r"motorcycles?|motorbikes?",
    "Music": r"music(?:al)?|melod(?:y|ies)|song(?:s)?|tune(?:s)?",
    "Run": r"running|jogging",
    "Screaming": r"scream(?:s|ing)?|shriek(?:s|ing)?",
    "Singing": r"sing(?:s|ing)?|sung",
    "Sliding_door": r"sliding doors?|doors? sliding",
    "Speech": r"speech|speak(?:s|ing|er)?|talk(?:s|ing)?|voices?|conversation(?:s)?",
    "Whispering": r"whisper(?:s|ing)?",
    "Zipper_(clothing)": r"zippers?|zipping|unzipping",
}
NEGATION = re.compile(r"\b(?:no|without|not|cannot hear|can't hear|absence of)\b")
BOUNDARY = re.compile(r"[,.!?:;\n]|\b(?:but|however)\b")


def mentioned(text, label):
    pattern = rf"\b(?:{ALIASES[label]})\b"
    for clause in BOUNDARY.split(text.lower()):
        for match in re.finditer(pattern, clause):
            if not NEGATION.search(clause[:match.start()]):
                return True
    return False


def polarity(text):
    match = re.match(r"^[\s*#\"'\-]*(yes|no)\b", text.lower())
    return int(match[1] == "yes") if match else None
