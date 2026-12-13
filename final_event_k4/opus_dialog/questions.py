"""Fixed event paraphrases and two counterbalanced question histories."""
NOUN = {
    "Walk_and_footsteps": "the sound of someone walking",
    "Crow": "a crow's call", "Laughter": "human laughter",
    "Vehicle_horn_and_car_horn_and_honking": "the sound of a vehicle honking",
    "Wind": "the sound of blowing wind", "Fireworks": "the sound of fireworks going off",
    "Engine": "the noise of a running engine", "Cough": "a person coughing",
    "Church_bell": "the ringing of church bells", "Clapping": "the sound of hands clapping",
    "Rain": "the sound of falling rain", "Toilet_flush": "the sound of a flushing toilet",
    "Breathing": "a person's breathing", "Conversation": "people having a conversation",
    "Motorcycle": "the sound of a motorbike", "Screaming": "a human scream",
    "Speech": "a human voice speaking", "Chatter": "people chatting",
    "Cheering": "the sound of people cheering", "Bicycle": "the sound of a bicycle",
    "Chewing_and_mastication": "a person chewing", "Music": "the sound of music",
    "Singing": "a singing voice", "Zipper_(clothing)": "the sound of a clothing zipper",
    "Drill": "the noise of a drill", "Boat_and_Water_vehicle": "the sound of a boat",
    "Drum": "the sound of a drum", "Sliding_door": "the sound of a sliding door",
    "Run": "the sound of a person running",
}

def turns(c):
    a,b=NOUN[c["wlabel"]],NOUN[c["tlabel"]]
    def forms(noun):
        return f"Is {noun} audible at any point in this clip?", f"Is this recording free of {noun}?"
    ap,an=forms(a); bp,bn=forms(b)
    items={"exact":(c["writer"],"same","old",0),"old_para":(ap,"same","old",0),
           "old_absent":(an,"opposite","old",1),"new":(c["followup"],"audio","new",0),
           "new_para":(bp,"audio","new",0),"new_absent":(bn,"audio","new",1)}
    if c["group"] % 2:
        order=["exact","old_absent","new","old_para","reference","new_para","new_absent"]
        relation,field="opposite","old"
    else:
        order=["exact","new_para","old_absent","new","reference","old_para","new_absent"]
        relation,field="audio","new"
    prior=items[order[3]][0]
    items["reference"]=(f'The previous question was "{prior}" Is the sound asked about in that question absent throughout the recording?',relation,field,1)
    return [(key,*items[key]) for key in order]
