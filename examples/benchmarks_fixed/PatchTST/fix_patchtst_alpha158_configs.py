from pathlib import Path
import yaml
import inspect
import importlib

CFG_DIR = Path("/home/mr/projects/quant-ml-qlib-main/quant-ml-qlib/examples/paper_exp/configs/patchtst")
CFG_FILES = sorted(CFG_DIR.glob("patchtst_alpha158_p*.yaml"))

# 常见别名映射：如果旧参数名不被接受，尝试自动改成新名字
ALIASES = {
    "n_epochs": ["epochs", "num_epochs"],
    "lr": ["learning_rate"],
    "early_stop": ["patience"],
}

def get_model_signature(cfg):
    model_cfg = cfg["task"]["model"]
    module_path = model_cfg["module_path"]
    class_name = model_cfg["class"]

    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)

    sig = inspect.signature(cls.__init__)
    params = sig.parameters

    accepted = set()
    has_var_kw = False
    for name, p in params.items():
        if name == "self":
            continue
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        accepted.add(name)

    return accepted, has_var_kw, module_path, class_name

for cfg_path in CFG_FILES:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    kwargs = cfg["task"]["model"].setdefault("kwargs", {})
    accepted, has_var_kw, module_path, class_name = get_model_signature(cfg)

    print(f"\n=== {cfg_path.name} ===")
    print(f"model = {module_path}.{class_name}")
    print(f"accepted args = {sorted(accepted)}")
    print(f"has **kwargs = {has_var_kw}")

    if has_var_kw:
        print("This PatchTST version accepts arbitrary kwargs; no filtering needed.")
        continue

    new_kwargs = {}
    removed = []
    renamed = []

    for k, v in kwargs.items():
        if k in accepted:
            new_kwargs[k] = v
            continue

        # 尝试别名替换
        mapped = None
        if k in ALIASES:
            for cand in ALIASES[k]:
                if cand in accepted and cand not in new_kwargs:
                    mapped = cand
                    break

        if mapped is not None:
            new_kwargs[mapped] = v
            renamed.append((k, mapped, v))
        else:
            removed.append((k, v))

    # 保留 d_feat=158（如果该版本接受）
    if "d_feat" in accepted:
        new_kwargs["d_feat"] = 158

    cfg["task"]["model"]["kwargs"] = new_kwargs
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print("renamed:", renamed if renamed else "None")
    print("removed:", removed if removed else "None")
    print("saved:", cfg_path)
