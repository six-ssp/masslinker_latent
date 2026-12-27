"""Locked roster-0 SFT population, including the separate all-source fit."""
from .math_boundary import synthetic_cards
from .protocol import messages, partition, sft_target, splits


def populations(sites, fold):
    if set(sites[:693]) != set(range(7)) or set(sites[693:]) != {7}:
        raise ValueError("unexpected roster layout")
    if type(fold) is not int or fold not in (1, 2, 3, 4):
        raise ValueError("expected a cross-cancer fold or 4 for all-source")
    sizes = [sum(partition(s) == k and s != 7 for s in sites) for k in (1, 2, 3)]
    if sizes != [254, 272, 167] or sum(s == 7 for s in sites) != 101:
        raise ValueError("unexpected population")
    if fold == 4:
        return list(range(693)), list(range(693, 794))
    return splits(sites, fold)


def training_pairs(tok, records, sites, fold):
    """Select actual sources first. Never apply any intervention to a fit."""
    train, test = populations(sites, fold)
    if len(records) != len(sites) or set(train) & set(test) or max(train) >= 693:
        raise ValueError("invalid development split")
    simulated = synthetic_cards()
    if len(simulated) != 32:
        raise ValueError("synthetic recipe mismatch")
    examples = []
    for row in [records[i] for i in train] + simulated:
        prompt = tok.apply_chat_template(messages(row), tokenize=True,
                                         add_generation_prompt=True, enable_thinking=False)
        answer = tok.encode(sft_target(row), add_special_tokens=False) + [tok.eos_token_id]
        examples.append((prompt, answer))
    return examples
