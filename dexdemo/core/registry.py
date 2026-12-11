from copy import deepcopy


class Registry:
    def __init__(self, specs):
        self.specs = dict(specs)
        self.plugins = {}

    def register(self, name, skill):
        if name in self.specs:
            raise ValueError("duplicate skill")
        self.specs[name] = skill.describe()
        self.plugins[name] = skill

    def schemas(self):
        return [{"name": name,
                 "description": f"{s.description} Requires: {s.pre}. Failures: {', '.join(s.failures) or 'none'}.",
                 "parameters": {"type": "object", "properties": deepcopy(s.params),
                                "required": list(s.params), "additionalProperties": False}}
                for name, s in self.specs.items()]

    def valid(self, name, args):
        plugin = self.plugins.get(name)
        validator = getattr(plugin, "accepts", None)
        if validator is not None:
            return validator(args)
        spec = self.specs.get(name)
        if not spec or not isinstance(args, dict) or args.keys() - spec.params.keys():
            return False
        for key, rule in spec.params.items():
            v = args.get(key)
            if v is None and "null" in rule["type"]:
                continue
            if rule["type"] == "array":
                if not isinstance(v, list) or not rule["minItems"] <= len(v) <= rule["maxItems"] or any(
                        not isinstance(x, str) or x not in rule["items"]["enum"] for x in v):
                    return False
            elif not isinstance(v, str) or not v.strip() or len(v) > 1024 or v not in rule.get("enum", [v]):
                return False
        return True
