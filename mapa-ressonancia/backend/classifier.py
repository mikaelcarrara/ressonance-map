NODE_COLORS = ["#7eb8f7", "#a78bfa", "#f59e6b", "#34d399", "#f472b6"]

TONE_MAP = [
    ({"luto", "medo", "raiva"},           "angústia coletiva"),
    ({"ternura", "saudade", "presença"},  "vulnerabilidade serena"),
    ({"busca", "ambivalência", "dúvida"}, "ansiedade esperançosa"),
    ({"urgência", "beleza", "renovação"}, "contemplação profunda"),
    ({"esperança", "gratidão", "coragem"},"leveza cautelosa"),
    ({"isolamento", "ruminação"},         "solidão silenciosa"),
    ({"resiliência", "renovação"},        "força tranquila"),
]

def build_nodes(similar: list[dict]) -> list[dict]:
    groups: dict[str, list] = {}
    for item in similar:
        t = item["theme"]
        if t not in groups:
            groups[t] = []
        groups[t].append(item)
    ranked = sorted(
        groups.items(),
        key=lambda x: sum(i["similarity"] for i in x[1]) / len(x[1]),
        reverse=True
    )
    nodes = []
    for i, (theme, items) in enumerate(ranked[:5]):
        avg_sim  = sum(x["similarity"] for x in items) / len(items)
        sim_pct  = max(30, min(99, int(avg_sim * 100)))
        best     = max(items, key=lambda x: x["similarity"])
        nodes.append({
            "id":         chr(65 + i),
            "similarity": sim_pct,
            "theme":      theme,
            "emotion":    best["emotion"],
            "color":      NODE_COLORS[i],
            "frag":       best["frag"],
        })
    return nodes

def collective_tone(nodes: list[dict]) -> str:
    emotions = {n["emotion"] for n in nodes}
    for emotion_set, tone in TONE_MAP:
        if emotions & emotion_set:
            return tone
    return "contemplação silenciosa"

