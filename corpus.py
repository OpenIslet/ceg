"""Reproduce Table 10 and the accompanying counts from the local OpenIslet graph."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics

RECEIPT = Path(__file__).resolve().with_name("corpus.json")


def require(test, problem):
    if not test:
        raise ValueError(problem)


def tally(items):
    return dict(sorted(Counter(items).items()))


def measure(raw):
    graph = json.loads(raw)
    reports = graph["studies"]
    arms, outcomes, edges = graph["arms"], graph["outcomes"], graph["edges"]
    records = graph["literature"]["records"]
    library = [row["graph_key"] for row in records if row["graph_key"]]
    require(len(records) == len({row["key"] for row in records}), "bibliography key collision")
    require(len(library) == len(reports) and set(library) == set(reports), "bibliographic crosswalk")
    descriptive = {k for k, s in reports.items() if s["record_class"] == "literature_report"}
    contents = {"studies": reports.values(), "arms": arms.values(),
                "outcomes": outcomes.values(), "edges": edges}
    counts, core, supplement = {}, {}, {}
    for section, rows in contents.items():
        parents = Counter(row["queue_id"] for row in rows)
        require(not parents.keys() - reports.keys(), section + " without parent")
        counts[section] = sum(parents.values())
        supplement[section] = sum(parents[key] for key in descriptive)
        core[section] = counts[section] - supplement[section]
        require(counts[section] == graph["counts"][section], section + " total")
        require(core[section] == graph["core_scope"]["counts"][section], "core " + section)
        if section in ("edges", "outcomes"):
            field = "links_count" if section == "edges" else "outcomes_count"
            require(all(parents[k] == row[field] for k, row in reports.items()), field)
    require(len(edges) == len({row["edge_id"] for row in edges}), "duplicate link")
    require(all(k == row["outcome_node_id"] for k, row in outcomes.items()), "outcome IDs")
    require(all(k == row["queue_id"] for k, row in reports.items()), "report IDs")
    variables = [v for row in reports.values() for v in row["variable_arm_ids"]]
    require(len(variables) == len(arms) and set(variables) == set(arms), "arm IDs")
    for k, row in reports.items():
        ids = row["variable_arm_ids"]
        require(all(arms[v]["queue_id"] == k for v in ids), "arm parent")
        if k in descriptive:
            require(len(ids) == row["links_count"] == 1, "report context or link")

    # Each descriptive outcome has a second, bibliographic representation.
    # Count once, require the representations to agree, and distinguish withheld results.
    seen, with_text = set(), set()
    status = Counter()
    for row in records:
        k = row["graph_key"]
        require(bool(row["outcomes"]) == (k in descriptive), "bibliographic outcomes")
        for item in row["outcomes"]:
            key = item["id"]
            result = outcomes[key]
            require(key not in seen and result["queue_id"] == k, "repeated or misplaced endpoint")
            seen.add(key)
            require((result["description"] or "") == item["text"], "description mismatch")
            require(result["review_status"] == item["status"], "status mismatch")
            kind = "descriptive" if item["text"].strip() else "restricted"
            require(result["stat_type"] == kind, "description inconsistent with status")
            if kind == "descriptive":
                with_text.add(k)
            status[kind] += 1
    require(len(seen) == supplement["outcomes"], "descriptive endpoint coverage")
    require(status["descriptive"] == graph["counts"]["described_endpoints"], "description count")
    require(status["restricted"] == graph["counts"]["restricted_endpoints"], "restricted count")
    n = [row["outcomes_count"] for row in reports.values()]
    return {
        "sha256": sha256(raw).hexdigest(), "byte_count": len(raw),
        "counts": counts, "core": core, "descriptive_collection": supplement,
        "bibliography": len(records), "reports_with_descriptions": len(with_text),
        "endpoint_status": dict(status), "classes": tally(r["record_class"] for r in reports.values()),
        "sources": tally((r.get("source_pin") or {}).get("source_type", "other") for r in outcomes.values()),
        "statistics": tally(r.get("stat_type", "other") for r in outcomes.values()),
        "outcomes_per_record": [min(n), *statistics.quantiles(n, n=4, method="inclusive"), max(n)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="path to context_evidence_graph.json")
    raw = parser.parse_args().graph.read_bytes()
    expected = json.loads(RECEIPT.read_text(encoding="utf-8"))
    require(sha256(raw).hexdigest() == expected["sha256"], "different graph from the article")
    result = measure(raw)
    require(result == expected, "graph metrics differ from corpus.json")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
