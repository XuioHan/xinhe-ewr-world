"""One-way v1 migration. Never import validation scores, suffixes or free-text point labels."""
import hashlib
import json

from .dynamics import Model, State, rollout
from .forecast import save_json
from .loop import split_prefix
from .mapping import mapping_contract


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_source(source, rows, model, base_url):
    manifest = load(source/"batch.json")
    if (manifest["rows"] != rows or manifest["model"] != model or manifest["base_url"] != base_url):
        raise ValueError("Previous model, dataset or cut frames differ. Use a matching v1 batch.")
    return hashlib.sha256((source/"batch.json").read_bytes()).hexdigest()


def import_episode(source,folder,clip,obs):
    old = source/folder.name
    if (source/"clips"/folder.name/"prefix.mp4").read_bytes() != (clip/"prefix.mp4").read_bytes():
        raise ValueError("Prefix bytes differ from the v1 source.")
    history = folder/"history"
    history.mkdir(exist_ok=True)
    head,times = split_prefix(obs)
    imported = {}
    errors = []
    # Select the earliest executable draft without consulting the withheld observations.
    for path in sorted((old/"history").glob("build_[0-9]*.json")):
        try:
            body = json.loads(load(path)["response"])
            body["state"].pop("attachments",None)
            model = Model.model_validate(body)
            rollout(model,model.state,model.rule,head,float(times[-1]),20)
        except (ValueError,KeyError,TypeError,AttributeError) as exc:
            errors.append(dict(file=path.name,problem=str(exc)[:300]))
            continue
        save_json(history/"build_accepted.json",model.model_dump())
        imported["build"] = path.name
        break
    original = old/"history"/"model.json"
    if imported and original.exists():
        frozen = load(original)
        frozen["state"].pop("attachments",None)
        if Model.model_validate(frozen) == model:
            previous = old/"history"/"revise_0.json"
            # v1 tuned its revision against a different velocity estimate. Never transfer
            # this historical correction to the new multi-source estimator.
            if previous.exists():
                errors.append(dict(file=previous.name,problem="Recompute revision for the v1.3 head state."))
            cut = old/"history"/"cut_state.json"
            if cut.exists():
                state = load(cut)
                owners = state.pop("attachments",None)
                updated = State.model_validate(state)
                save_json(history/"update_state_accepted.json",updated.model_dump())
                imported["update_state"] = cut.name
                contract = mapping_contract([b.name for b in model.scene.bodies],len(obs.xy[-1]))
                try:
                    mapping = contract(query_body_map=owners)
                except ValueError:
                    errors.append(dict(file=cut.name,problem="Invalid v1 final ownership. Remap separately."))
                else:
                    (folder/"mapping").mkdir(exist_ok=True)
                    save_json(folder/"mapping"/"query_body_map_accepted.json",mapping.model_dump())
                    imported["query_body_map"] = cut.name
    report = dict(stages=imported, skipped=errors,source=str(old))
    save_json(folder/"recovery.json",report)
    return report
