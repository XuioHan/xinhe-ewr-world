"""Bounded local corrections with stage checkpoints and persistent retry seeds."""
import json

from pydantic import ValidationError

from adapters.reuse import PendingCallError as PendingCall
from .forecast import PredictionFailure, save_json
from .evidence import add_evidence, extract, GUIDES


def correction(contract, raw, error):
    """Keep validated fields on the host. Only request the failing field(s)."""
    schema = contract.model_json_schema()
    properties = schema["properties"]
    try:
        previous = json.loads(raw)
    except ValueError:
        previous = None
    if not isinstance(previous, dict):
        return {}, schema, "Malformed JSON. Return one complete object for this stage."
    keys = set()
    if isinstance(error, ValidationError):
        for item in error.errors():
            loc = item["loc"]
            if loc and loc[0] in properties:
                keys.add(loc[0])
    if not keys and contract.__name__ == "Model":
        message = str(error)
        if "Movable objects" in message:
            keys = {"movable"}
        elif "Supported objects" in message:
            keys = {"supported"}
        elif "Group and supported" in message:
            keys = {"rigid_group", "supported"}
        elif "Palm must be" in message:
            keys = {"state"}
        else:
            keys = {"scene"}
    if not keys:
        keys = set(properties)
    keys.update(k for k in schema["required"] if k not in previous)
    fixed = {k:v for k,v in previous.items() if k in properties and k not in keys}
    patch = dict(schema, properties={k:v for k,v in properties.items() if k in keys},
                 required=sorted(keys),additionalProperties=False)
    hint = "Return only " + ", ".join(sorted(keys)) + ". All other fields are locked."
    if keys == {"scene"}:
        hint += ' Use the outer object {"scene":{...}}.'
    if "query_body_map" in properties:
        field = properties["query_body_map"]
        old = previous.get("query_body_map")
        got = len(old) if isinstance(old,list) else "missing or not an array"
        names = field["items"]["enum"]
        bad = [i for i,v in enumerate(old,1) if v not in names] if isinstance(old,list) else []
        hint += (f" query_body_map must contain exactly {field['minItems']} names, got {got}. "
                 f"Invalid 1-based positions: {bad}. Repeat names for shared bodies. "
                 f"Allowed names: {names}. Each position corresponds to one numbered point.")
    return fixed,patch,hint


def ask(adapter, folder, role, prompt, contract, validate, retries=1):
    checkpoint = folder/f"{role}_accepted.json"
    if checkpoint.exists():
        try:
            result = contract.model_validate_json(checkpoint.read_text(encoding="utf8"))
            return result,validate(result)
        except ValueError as exc:
            # Retain a rejected imported stage for audit and regenerate only that stage.
            record = dict(error=str(exc)[:1200],data=checkpoint.read_text(encoding="utf8"))
            save_json(folder/f"{role}_rejected_checkpoint.json",record)
            checkpoint.unlink()
    if adapter is None:
        raise PendingCall(role)
    counter = folder/"retry_seeds.json"
    offset = json.loads(counter.read_text(encoding="utf8")).get(role,0) if counter.exists() else 0
    conversation,schema = add_evidence(role,list(prompt),contract.model_json_schema())
    cap = {"build":6000,"hypotheses":3000}.get(role,1800) + (800 if role in GUIDES else 0)
    fixed = {}
    for i in range(retries+1):
        reply = adapter.generate(role, conversation, schema, cap,
                                 adapter.max_cost_usd, seed=offset+i)
        record = dict(cached=reply.cached,tokens_in=reply.prompt_tokens,tokens_out=reply.completion_tokens,
                      finish=reply.metadata.get("finish_reason"),response=reply.content,
                      requested_fields=list(schema["properties"]),seed=offset+i)
        path = folder/f"{role}_{offset+i}.json"
        try:
            data = json.loads(reply.content)
            extract(role,data,record)
            if i:
                # Bare scene is unambiguous only for this one-field model repair.
                if (role == "build" and set(schema["properties"]) == {"scene"}
                        and isinstance(data, dict) and set(data) == {"camera","floor_color","bodies"}):
                    data = {"scene": data}
                    record["normalization"] = "wrapped_bare_scene"
                if not isinstance(data,dict) or set(data) != set(schema["properties"]):
                    raise ValueError("Patch must contain only the requested fields.")
                data = {**fixed,**data}
            result = contract.model_validate(data)
            value = validate(result)
        except ValueError as exc:
            record["error"] = str(exc)[:1200]
            save_json(path,record)
            if i == retries:
                failure = PredictionFailure(record["error"])
                failure.role = role
                raise failure from exc
            fixed,schema,hint = correction(contract,reply.content,exc)
            conversation.extend([dict(role="assistant",content=reply.content),
                                 dict(role="user",content=hint+" Do not repeat evidence_summary on repair. Validation error: "+record["error"])])
        else:
            save_json(path,record)
            save_json(checkpoint,result.model_dump())
            return result,value
