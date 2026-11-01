"""CLI del plan: mantiene sincronizados planning/project_plan.yaml, las issues y el GitHub Project.

    python planning/plan.py check                      # YAML válido y coherente con issues y Project
    python planning/plan.py status F1.2 in_progress    # cambia el estado en el YAML y en el Project
    python planning/plan.py unblocked [--apply]        # tareas en backlog cuyas dependencias ya están done
    python planning/plan.py pr-check --body "..."      # (CI) las issues que cierra un PR están done en el YAML

El token sale de $GITHUB_TOKEN o de `gh auth token`. Para tocar el Project hace falta el scope `project`
(`gh auth refresh -s project`); sin él, `status` actualiza el YAML y avisa.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

PLAN = Path(__file__).with_name("project_plan.yaml")
STATUSES = ["backlog", "ready", "in_progress", "review", "done"]
PROJECT_STATUS = {"backlog": "Backlog", "ready": "Ready", "in_progress": "In Progress",
                  "review": "Review", "done": "Done"}
CLOSING = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#(\d+)", re.I)


# --------------------------------------------------------------------- plan
def load():
    return yaml.safe_load(PLAN.read_text())


def units(plan):
    out = []
    for ph in plan["phases"]:
        out.append(dict(ph, kind="phase", parent=None))
        for t in ph.get("tasks", []):
            out.append(dict(t, kind="task", parent=ph["id"]))
    for d in plan.get("deliveries", []):
        out.append(dict(d, kind="delivery", parent=None))
    return out


def validate(plan):
    errors = []
    us = units(plan)
    ids = [u["id"] for u in us]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        errors.append(f"ids duplicados: {sorted(dup)}")
    known = set(ids)
    issues = [u.get("issue") for u in us if u.get("issue")]
    if len(issues) != len(set(issues)):
        errors.append("hay dos unidades con el mismo número de issue")
    for u in us:
        if u["status"] not in STATUSES:
            errors.append(f"{u['id']}: status inválido '{u['status']}'")
        if not u.get("issue"):
            errors.append(f"{u['id']}: falta 'issue'")
        for b in u.get("blocked_by", []):
            if b not in known:
                errors.append(f"{u['id']}: blocked_by desconocido '{b}'")
    by_id = {u["id"]: u for u in us}
    for u in us:
        if u["kind"] == "phase" and u["status"] == "done":
            open_tasks = [t["id"] for t in u.get("tasks", []) if t["status"] != "done"]
            if open_tasks:
                errors.append(f"{u['id']}: fase done con tareas abiertas {open_tasks}")
        if u["status"] in ("in_progress", "review", "done"):
            pending = [b for b in u.get("blocked_by", []) if by_id[b]["status"] != "done"]
            if pending and u["status"] == "done":
                errors.append(f"{u['id']}: done con dependencias abiertas {pending}")
    return errors


def set_status_in_file(uid, status):
    """Reemplaza el `status:` de la unidad `uid` sin reformatear el resto del YAML."""
    lines = PLAN.read_text().split("\n")
    start = next((i for i, l in enumerate(lines) if re.fullmatch(rf"\s*- id: {re.escape(uid)}", l)), None)
    if start is None:
        sys.exit(f"no existe la unidad {uid} en {PLAN.name}")
    indent = len(lines[start]) - len(lines[start].lstrip()) + 2
    for i in range(start + 1, len(lines)):
        l = lines[i]
        if re.match(r"\s*- id: ", l) and len(l) - len(l.lstrip()) <= indent:
            break
        if l.startswith(" " * indent + "status:"):
            lines[i] = " " * indent + f"status: {status}"
            PLAN.write_text("\n".join(lines))
            return
    sys.exit(f"{uid}: no encontré su línea status")


# ------------------------------------------------------------------- github
def token():
    t = os.environ.get("GITHUB_TOKEN")
    if t:
        return t
    try:
        return subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        sys.exit("sin token: define GITHUB_TOKEN o inicia sesión con `gh auth login`")


def api(method, path, body=None):
    url = "https://api.github.com" + path
    r = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Authorization": f"Bearer {token()}",
                                        "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(r) as resp:
        txt = resp.read().decode()
        return json.loads(txt) if txt else None


def gql(query, **variables):
    out = api("POST", "/graphql", {"query": query, "variables": variables})
    if out.get("errors"):
        raise RuntimeError(out["errors"][0].get("message"))
    return out["data"]


def issue_states(repo):
    states, page = {}, 1
    while True:
        batch = api("GET", f"/repos/{repo}/issues?state=all&per_page=100&page={page}")
        if not batch:
            return states
        for it in batch:
            if "pull_request" not in it:
                states[it["number"]] = it["state"]
        page += 1


def project(plan):
    """(project_id, status_field_id, {opción: id}, {issue_number: (item_id, status)}) o None."""
    gp = plan["project"].get("github_project") or {}
    if not gp.get("number"):
        return None
    q = """query($l:String!,$n:Int!,$a:String){user(login:$l){projectV2(number:$n){id
             field(name:"Status"){... on ProjectV2SingleSelectField{id options{id name}}}
             items(first:100,after:$a){pageInfo{hasNextPage endCursor} nodes{id
               content{... on Issue{number}}
               fieldValueByName(name:"Status"){... on ProjectV2ItemFieldSingleSelectValue{name}}}}}}}"""
    items, after = {}, None
    while True:
        try:
            p = gql(q, l=gp["owner"], n=gp["number"], a=after)["user"]["projectV2"]
        except (RuntimeError, urllib.error.HTTPError) as e:
            print(f"aviso: no pude leer el Project ({e}); revisa el scope `project` del token")
            return None
        for n in p["items"]["nodes"]:
            if n["content"]:
                items[n["content"]["number"]] = (n["id"], (n["fieldValueByName"] or {}).get("name"))
        if not p["items"]["pageInfo"]["hasNextPage"]:
            break
        after = p["items"]["pageInfo"]["endCursor"]
    opts = {o["name"]: o["id"] for o in p["field"]["options"]}
    return p["id"], p["field"]["id"], opts, items


def set_project_status(proj, issue, status):
    if proj is None:
        return False
    pid, fid, opts, items = proj
    if issue not in items:
        print(f"aviso: la issue #{issue} no está en el Project")
        return False
    gql("""mutation($p:ID!,$i:ID!,$f:ID!,$o:String!){updateProjectV2ItemFieldValue(input:{
           projectId:$p,itemId:$i,fieldId:$f,value:{singleSelectOptionId:$o}}){projectV2Item{id}}}""",
        p=pid, i=items[issue][0], f=fid, o=opts[PROJECT_STATUS[status]])
    return True


def drop_blocked_label(repo, issue):
    try:
        api("DELETE", f"/repos/{repo}/issues/{issue}/labels/blocked")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise


# ----------------------------------------------------------------- comandos
def cmd_check(args):
    plan = load()
    errors = validate(plan)
    warnings = []
    repo = plan["project"]["repo"]
    try:
        states = issue_states(repo)
    except (urllib.error.HTTPError, SystemExit) as e:
        states = None
        warnings.append(f"no pude leer las issues de {repo}: {e}")
    proj = None if args.ci else project(plan)
    for u in units(plan):
        n = u.get("issue")
        if states is not None and n:
            st = states.get(n)
            if st is None:
                errors.append(f"{u['id']}: la issue #{n} no existe")
            elif st == "closed" and u["status"] != "done":
                errors.append(f"{u['id']}: la issue #{n} está cerrada pero el YAML dice '{u['status']}'")
            elif st == "open" and u["status"] == "done":
                warnings.append(f"{u['id']}: done en el YAML pero #{n} sigue abierta "
                                "(normal si el PR que la cierra aún no se mergea)")
        if proj and n in proj[3]:
            ps = proj[3][n][1]
            if ps != PROJECT_STATUS[u["status"]]:
                warnings.append(f"{u['id']}: Project dice '{ps}', YAML dice '{u['status']}'")
    for w in warnings:
        print("aviso:", w)
    for e in errors:
        print("ERROR:", e)
    print(f"{len(errors)} errores, {len(warnings)} avisos")
    sys.exit(1 if errors else 0)


def cmd_status(args):
    if args.status not in STATUSES:
        sys.exit(f"status debe ser uno de {STATUSES}")
    plan = load()
    by_id = {u["id"]: u for u in units(plan)}
    u = by_id.get(args.id) or sys.exit(f"no existe la unidad {args.id}")
    changes = [(u, args.status)]
    parent = by_id.get(u["parent"]) if u["parent"] else None
    if parent and args.status in ("in_progress", "review", "done") and parent["status"] in ("backlog", "ready"):
        changes.append((parent, "in_progress"))
    proj = project(plan)
    for unit, st in changes:
        set_status_in_file(unit["id"], st)
        synced = set_project_status(proj, unit["issue"], st)
        if st in ("ready", "in_progress"):
            drop_blocked_label(plan["project"]["repo"], unit["issue"])
        print(f"{unit['id']} (#{unit['issue']}): {unit['status']} -> {st}"
              + ("" if synced else "  [Project NO actualizado]"))
    errors = validate(load())
    if errors:
        print("\n".join("ERROR: " + e for e in errors))
        sys.exit(1)
    if args.status == "done" and u["kind"] == "task":
        print(f"Recuerda: el PR debe incluir `Closes #{u['issue']}` y este cambio del YAML.")
    if args.status == "done" and u["kind"] == "phase":
        print(f"Fase cerrada: cierra #{u['issue']} a mano con un comentario que cite la evidencia.")


def cmd_unblocked(args):
    plan = load()
    by_id = {u["id"]: u for u in units(plan)}
    ready = [u for u in by_id.values()
             if u["status"] == "backlog" and u.get("blocked_by")
             and all(by_id[b]["status"] == "done" for b in u["blocked_by"])]
    if not ready:
        print("ninguna tarea nueva desbloqueada")
        return
    proj = project(plan) if args.apply else None
    for u in ready:
        print(f"{u['id']} (#{u['issue']}) {u['name']}")
        if args.apply:
            set_status_in_file(u["id"], "ready")
            set_project_status(proj, u["issue"], "ready")
            drop_blocked_label(plan["project"]["repo"], u["issue"])
    if args.apply:
        print(f"{len(ready)} tareas pasadas a ready (YAML, Project y label `blocked`)")


def cmd_pr_check(args):
    plan = load()
    errors = validate(plan)
    by_issue = {u["issue"]: u for u in units(plan) if u.get("issue")}
    closes = [int(n) for n in CLOSING.findall(args.body or "")]
    for n in closes:
        u = by_issue.get(n)
        if u is None:
            continue
        if u["status"] != "done":
            errors.append(f"el PR cierra #{n} ({u['id']}) pero el YAML dice '{u['status']}'. "
                          f"Corre: python planning/plan.py status {u['id']} done")
        if u["kind"] == "phase":
            print(f"aviso: el PR cierra la fase {u['id']}; confirma que se cumple su criterio de salida")
    for e in errors:
        print("ERROR:", e)
    print(f"issues cerradas por el PR: {closes or 'ninguna'}; {len(errors)} errores")
    sys.exit(1 if errors else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--ci", action="store_true", help="no consulta el Project")
    c.set_defaults(f=cmd_check)
    s = sub.add_parser("status"); s.add_argument("id"); s.add_argument("status"); s.set_defaults(f=cmd_status)
    b = sub.add_parser("unblocked"); b.add_argument("--apply", action="store_true"); b.set_defaults(f=cmd_unblocked)
    p = sub.add_parser("pr-check"); p.add_argument("--body", default=""); p.set_defaults(f=cmd_pr_check)
    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
