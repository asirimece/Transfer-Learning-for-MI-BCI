import re

    
def prefix_mtl_keys(state_dict):
    new_sd = {}
    for key, val in state_dict.items():
        if key.startswith("shared_backbone") or key.startswith("heads"):
            new_sd[f"mtl_net.{key}"] = val
        else:
            new_sd[key] = val
    return new_sd


def extract_head_keys_from_state(keys):
    pat = re.compile(r"(?:^|\.)(?:mtl_net\.)?heads\.([^\.]+)\.")
    out = set()
    for k in keys:
        m = pat.search(k)
        if m:
            out.add(m.group(1))
    return sorted(out)


def state_has_head(state, head_key):
    prefixes = (f"heads.{head_key}.", f"mtl_net.heads.{head_key}.")
    return any(any(k.startswith(p) for p in prefixes) for k in state.keys())


def convert_state_dict_keys(state_dict):
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("shared_backbone") or key.startswith("heads"):
            new_key = "mtl_net." + key
        else:
            new_key = key
        new_state_dict[new_key] = value
    return new_state_dict


