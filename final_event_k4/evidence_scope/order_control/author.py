"""Independent, free drafting of matched conversations without a recording or its event order."""
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoProcessor, Gemma3nForConditionalGeneration

D = Path("final_event_k4/evidence_scope/order_control")


def brief(item):
    first, second, third = item["terms"]
    subject = item["terms"][item["focus"]]
    polarity = "was audible" if item["positive"] else "was completely absent"
    return f"""Write a natural English conversation between two people listening back to one short field recording. They can use fragments, repairs, or ordinary paraphrase. Choose your own context and number of exchanges (2 to 5). Do not assume an event source, exact spoken words, timing, loudness, or a story that isn't given.
The only facts either speaker can establish are that these three sounds occurred: {first}, {second}, and {third}. Establish all three explicitly through the listener's replies. No speaker knows their order. Mentioning sounds in an answer must not imply a sequence in the recording. Avoid acoustic details unsupported by these facts. Leave both {first} and {second} equally salient in the final exchange so that a later ambiguous reference could genuinely pick either.
Write THREE alternative final turns by the questioner, each continuing that identical history on its own. They should each sound like something someone would actually ask in this conversation. Make the first a yes/no check of the proposition that {subject} {polarity}. For a negative proposition prefer a clear paraphrase of absence such as asking if it was missing or never appeared, so that yes would endorse absence. Make the second a yes/no check whether the **first occurrence** of {item["left"]} started before the first occurrence of {item["right"]}. The third should be under-specified in which of these two sounds the speaker means, with two plausible readings asking opposite first-occurrence orders. Do not name the possible interpretations in the ambiguous question itself. You have no information about which event started first. For each alternative provide just the question, never an answer.
Use no placeholders, stage directions, commentary, turn numbering, or invented factual detail. Return only JSON of this form: {{"history":[["question","reply"], ...],"equivalent":"question","order":"question","ambiguous":"question"}}."""


def main():
    catalog = json.loads((D / "briefs.json").read_text())
    checkpoint = D.parent.parent / "cache/panel/gemma3n"
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = Gemma3nForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16).eval()
    path = D / "drafts.json"
    docs = json.loads(path.read_text()) if path.exists() else {}
    for i, item in enumerate(catalog):
        prompt = brief(item)
        key = item["id"]
        if key in docs:
            assert docs[key]["prompt"] == prompt
            continue
        text = processor.apply_chat_template([dict(role="user", content=[dict(type="text", text=prompt)])],
                                             tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.manual_seed(317042+i)
        with torch.inference_mode():
            ids = model.generate(**inputs, do_sample=True, temperature=.78, top_p=.92, num_return_sequences=2,
                                 max_new_tokens=420, pad_token_id=processor.tokenizer.pad_token_id)
        raw = processor.tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        docs[key] = dict(prompt=prompt, raw=raw, writer="Gemma-3n", seed=317042+i,
                         prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
        part = path.with_suffix(".part")
        part.write_text(json.dumps(docs, indent=2, ensure_ascii=False)+"\n")
        part.replace(path)
    print("Independent conversation proposals:", len(docs))


if __name__ == "__main__":
    main()
