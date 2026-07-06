"""
graph_store.py — Stores entities and relationships in a NetworkX graph.

NetworkX is a Python graph library — same concept as Neo4j but no server needed.
In production you'd replace this with Neo4j + Cypher queries.

Graph structure:
  Nodes = entities   (Sarah Chen, TechCorp, San Francisco)
  Edges = relationships  (Sarah Chen --CEO_OF--> TechCorp)
"""

import json
import os
import networkx as nx

GRAPH_PATH = os.path.join(os.path.dirname(__file__), "knowledge_graph.json")


def load_graph() -> nx.DiGraph:
    """Load graph from disk. Returns empty graph if none exists."""
    if os.path.exists(GRAPH_PATH):
        with open(GRAPH_PATH) as f:
            data = json.load(f)
        return nx.node_link_graph(data, directed=True, multigraph=False)
    return nx.DiGraph()


def save_graph(G: nx.DiGraph):
    with open(GRAPH_PATH, "w") as f:
        json.dump(nx.node_link_data(G), f, indent=2)


def add_to_graph(G: nx.DiGraph, entities: list[dict], relationships: list[dict]) -> nx.DiGraph:
    """Add extracted entities and relationships into the graph."""
    for e in entities:
        name = e.get("name", "").strip()
        if name:
            G.add_node(name, type=e.get("type", "Unknown"))

    for r in relationships:
        frm = r.get("from", "").strip()
        to  = r.get("to", "").strip()
        rel = r.get("relationship", "RELATED_TO").strip()
        if frm and to:
            G.add_edge(frm, to, relationship=rel)

    return G


def find_neighbors(G: nx.DiGraph, entity: str, hops: int = 2) -> list[dict]:
    """
    Find all entities connected to the given entity within N hops.
    Searches both directions (outgoing + incoming edges).

    Example: find_neighbors(G, "Sarah Chen", hops=2)
    Hop 1: TechCorp (CEO_OF)
    Hop 2: San Francisco (LOCATED_IN), Marcus Reid (CO_FOUNDED_WITH)
    """
    if entity not in G:
        return []

    results  = []
    frontier = {entity}
    visited  = {entity}

    for hop in range(1, hops + 1):
        next_frontier = set()

        for node in frontier:
            # Outgoing: node → neighbor
            for neighbor in G.successors(node):
                rel = G.edges[node, neighbor].get("relationship", "RELATED_TO")
                results.append({
                    "from":         node,
                    "relationship": rel,
                    "to":           neighbor,
                    "to_type":      G.nodes[neighbor].get("type", "Unknown"),
                    "hop":          hop,
                })
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)

            # Incoming: predecessor → node
            for pred in G.predecessors(node):
                rel = G.edges[pred, node].get("relationship", "RELATED_TO")
                results.append({
                    "from":         pred,
                    "relationship": rel,
                    "to":           node,
                    "to_type":      G.nodes[node].get("type", "Unknown"),
                    "hop":          hop,
                })
                if pred not in visited:
                    next_frontier.add(pred)
                    visited.add(pred)

        frontier = next_frontier

    return results


def extract_entities_from_question(G: nx.DiGraph, question: str) -> list[str]:
    """
    Find which graph nodes are mentioned in the question.
    Simple string match — no LLM needed.
    """
    question_lower = question.lower()
    return [
        node for node in G.nodes
        if node.lower() in question_lower
    ]


def graph_context(G: nx.DiGraph, question: str, hops: int = 2) -> str:
    """
    Find entities mentioned in question → traverse graph → return as text.
    This text becomes part of the LLM context.
    """
    entities = extract_entities_from_question(G, question)

    if not entities:
        return ""

    print(f"\n  GRAPH TRAVERSAL")
    print(f"  Entities found in question: {entities}")

    all_relations = []
    for entity in entities:
        rels = find_neighbors(G, entity, hops=hops)
        print(f"  '{entity}' → {len(rels)} connected facts (up to {hops} hops)")
        for r in rels:
            print(f"    hop{r['hop']}: {r['from']} --{r['relationship']}--> {r['to']} [{r['to_type']}]")
        all_relations.extend(rels)

    if not all_relations:
        return ""

    # Format as readable text for LLM
    lines = ["KNOWLEDGE GRAPH FACTS:"]
    seen  = set()
    for r in all_relations:
        line = f"  {r['from']} --[{r['relationship']}]--> {r['to']} (type: {r['to_type']})"
        if line not in seen:
            lines.append(line)
            seen.add(line)

    return "\n".join(lines)


def get_stats(G: nx.DiGraph) -> dict:
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "entity_types": {},
    }


def clear_graph():
    if os.path.exists(GRAPH_PATH):
        os.remove(GRAPH_PATH)
    print("Graph cleared.")
