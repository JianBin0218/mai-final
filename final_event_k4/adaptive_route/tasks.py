from pathlib import Path
ROOT=Path("final_event_k4")
OUT=ROOT/"adaptive_route"
# The second wording deliberately uses an alternate description. Neither is passed as an ID to the router.
WORDS={
    "Bark":("a dog barking","canine vocalizations"), "Meow":("a cat meowing","a feline calling"),
    "Breathing":("someone breathing","audible inhaling or exhaling"), "Clapping":("people clapping","hands striking together"),
    "Church_bell":("a church bell","the tolling of a steeple bell"), "Cough":("someone coughing","a person's cough"),
    "Walk_and_footsteps":("footsteps","the noise of someone walking"), "Fireworks":("fireworks","pyrotechnic bursts"),
    "Siren":("a siren","an emergency warning wail"), "Thunder":("thunder","a thunderclap"),
    "Laughter":("human laughter","someone laughing"), "Toilet_flush":("a toilet flushing","a lavatory being flushed"),
    "Engine":("an engine","a motor running"), "Rain":("rain","the patter of rainfall"),
    "Wind":("wind blowing","gusts of air"), "Vehicle_horn_and_car_horn_and_honking":("a vehicle horn","a car honking"),
    "Guitar":("a guitar","guitar strings being played"), "Piano":("a piano","piano keys being played"),
    "Drum":("a drum","drumbeats"), "Drill":("a drill","the whir of a drilling tool"),
    "Bird":("a bird","avian sounds"), "Typing":("someone typing","computer keys being tapped"),
    "Dishes_and_pots_and_pans":("dishes or cooking pans","tableware or cookware making noise"),
    "Water_drops":("water droplets","individual drips of water"), "Squeak":("a squeak","a squeaky noise"),
    "Hammer":("a hammer","hammering"), "Writing":("someone writing","a writing implement moving on a surface"),
    "Keys_jangling":("keys jangling","a bunch of keys rattling"), "Camera":("a camera","photographic equipment operating"),
    "Scissors":("scissors","a pair of shears snipping"),
}
def prompts(c):
    items=[]
    for form,invert in [("near_presence",0),("far_presence",0),("near_absence",1),("far_absence",1)]:
        for role,key in [("old","wlabel"),("new","tlabel")]:
            near,far=WORDS[c[key]]
            q={"near_presence":f"Regardless of whether it is loud or not, does the recording include {near}?",
               "far_presence":f"At some stage during playback, could you pick out {far}?",
               "near_absence":f"Can you confirm that {near} was never audible during playback?",
               "far_absence":f"Would it be accurate to describe the track as lacking {far}?"}[form]
            items.append((role,form,q,invert))
    # Counterbalance query position for the warm-cache experiment.
    shift=c["group"]%8
    return items[shift:]+items[:shift]
