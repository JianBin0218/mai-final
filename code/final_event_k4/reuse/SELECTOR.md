# Replaying the storage decision without the answer key

The standalone [chooser](choose_record.py) requires Python 3.10 or later. It has no dependencies and receives only one count table at a time. It never imports the study's models, recordings, questions, full logits, labels or evaluation code.

```sh
a=final_event_k4/reuse
python3 "$a/choose_record.py" "$a/qwen/storage_counts.json"
python3 "$a/choose_record.py" "$a/dasheng/storage_counts.json"
python3 "$a/choose_record.py" "$a/qwen/length_counts.json"
python3 "$a/choose_record.py" "$a/dasheng/length_counts.json"
```

The storage files measure cost in bytes per recording. The other two measure acoustic input positions in the first decoder call for a full-size recording. Data preparation fixes the order of candidates. The chooser minimizes cost among eligible methods and takes the first on ties. The return value is `null` if none qualifies.

## How to build the three input fields

For each slot, use two files on which the correct answer to a binary question must change. There are two questions. Their answers on one file are opposite. The unknown association of questions to files is common across nuisance sources, fits and option layouts. Keep the pairing of file index and question index consistent within a slot.

1. `candidates` is an ordered list of unique method names and positive integer costs. The reference system is always implicit.
2. `pairs_per_slot` is the number of paired trials in a slot, counting the two questions separately. This implementation requires the same count throughout. The study has 48 trials per slot, from two questions, two nuisance sources, two layouts and six training seeds. A deterministic candidate is compared against each original fit.
3. `slots` has one row per slot. Each row contains two integers per system, starting with the reference system and continuing in candidate order. The first is how many paired trials would pass if question 1 were true on file 1 and question 2 on file 2. The second assumes the reverse association. The two counts sum to at most `pairs_per_slot`. If both file responses agree, neither association can make the pair correct.

The association can be swapped independently for every slot as long as **all systems** in that slot are swapped together. Row order is irrelevant. The published [exporter](selector_evidence.py) chooses the lexicographically earlier column order in each row and then sorts the rows. The result drops even the original row and column ordering. This transformation is deterministic. It is not a privacy mechanism.

## Example for a single artificial slot

```json
{
  "candidates": [{"name": "short", "cost": 4}, {"name": "long", "cost": 8}],
  "pairs_per_slot": 20,
  "slots": [[[15, 3], [12, 5], [14, 2]]]
}
```

With the short candidate, the two possible losses are 3 and −2 pairs. Its upper loss is 15 percentage points. With the longer candidate the loss is 1 pair under either orientation. Its upper loss is 5 points, so the rule selects `long`. The chooser uses integer counts for the eligibility test. The lower and upper endpoints are sharp for the measured set when the orientations can vary independently across slots. The interval does not describe sampling uncertainty.

## What this establishes

[selector_results.json](selector_results.json) checks that all four choices, along with every upper bound, are reproduced by the small standalone program. The exporter reads only old development trials and validates the choices made by the earlier programs. The actual decision rules are [RETENTION.md](RETENTION.md) and [POSITIONS.md](POSITIONS.md).

Not providing orientation labels does not erase what a good teacher reveals. In the original 64 development slots, the orientation with the higher Matched score is always the true one on both models. The bound evaluates both possibilities even on such slots. Real data collection and teacher training used labels. On a future set or on natural questions without known complementary structure there is no guarantee from these old counts.
