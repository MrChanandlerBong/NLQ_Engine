"""
relation_builder.py — builds a graph of table relationships from FKs,
and finds JOIN paths between tables at query time.

Why this matters:
  When a question spans multiple tables, the LLM has to figure out the JOIN
  path on its own. With 250 tables and complex FK chains, it guesses wrong
  often. This file gives the LLM the exact JOIN syntax to use instead of
  forcing it to remember which column connects to which.

How it works:
  1. At setup time: build a NetworkX graph from the schema's FK relationships.
     Each table is a node. Each FK is an edge with the column names attached.
  2. At query time: given the list of relevant tables, find all JOIN paths
     between them. Format as "orders.customer_id = customers.id" lines.
  3. Those lines get injected into the SQL gen prompt.

For a 3-table sample DB this barely matters. For a 250-table enterprise DB
where customers → orders → order_items → products is a 3-hop join, this
is the difference between working SQL and hallucinated SQL.
"""

import sys
import json
from pathlib import Path
import networkx as nx


def build_graph(schema: dict) -> nx.DiGraph:
    """
    Build a directed graph from the schema's FK relationships.

    Args:
        schema: dict from schema_crawler with structure:
            {
              "tables": {
                "<table_name>": {
                  "columns": [...],
                  "foreign_keys": [{"column": "...", "references_table": "...", "references_column": "..."}],
                  ...
                }
              }
            }

    Returns:
        Directed graph. Nodes = table names. Edges = FK relationships.
        Edge data: {"from_col": str, "to_col": str}
    """
    g = nx.DiGraph()

    # Add all tables as nodes
    for table_name in schema["tables"]:
        g.add_node(table_name)

    # Add edges for each FK
    for table_name, info in schema["tables"].items():
        for fk in info.get("foreign_keys", []):
            target = fk["references_table"]
            from_col = fk["column"]
            to_col = fk["references_column"]
            # Only add if target table exists in schema
            if target in schema["tables"]:
                g.add_edge(table_name, target, from_col=from_col, to_col=to_col)

    return g


def find_join_path(graph: nx.DiGraph, table_a: str, table_b: str) -> list:
    """
    Find the shortest JOIN path between two tables.

    Uses undirected traversal — FKs go one way but JOINs work either direction.

    Returns:
        List of edge dicts like:
        [{"from_table": "orders", "from_col": "customer_id", "to_table": "customers", "to_col": "id"}, ...]
        Empty list if no path exists.
    """
    if table_a == table_b or table_a not in graph or table_b not in graph:
        return []

    # Use undirected graph for path finding — we can JOIN either way
    undirected = graph.to_undirected()

    try:
        path_nodes = nx.shortest_path(undirected, table_a, table_b)
    except nx.NetworkXNoPath:
        return []

    # Convert node path to edge list with column info
    edges = []
    for i in range(len(path_nodes) - 1):
        a, b = path_nodes[i], path_nodes[i + 1]
        # Edge could be in either direction in the original directed graph
        if graph.has_edge(a, b):
            data = graph.get_edge_data(a, b)
            edges.append({
                "from_table": a, "from_col": data["from_col"],
                "to_table": b, "to_col": data["to_col"],
            })
        elif graph.has_edge(b, a):
            data = graph.get_edge_data(b, a)
            edges.append({
                "from_table": a, "from_col": data["to_col"],
                "to_table": b, "to_col": data["from_col"],
            })
    return edges


def find_join_paths_for_tables(graph: nx.DiGraph, tables: list) -> list:
    """
    Given a list of relevant tables, find all the FK relationships connecting them.

    Returns a deduplicated list of edges (no path duplicates).
    """
    if len(tables) < 2:
        return []

    seen_edges = set()
    all_edges = []

    # For every pair, find the shortest path and collect edges
    for i, t1 in enumerate(tables):
        for t2 in tables[i + 1:]:
            path = find_join_path(graph, t1, t2)
            for edge in path:
                # Dedup by the column relationship
                key = tuple(sorted([
                    f"{edge['from_table']}.{edge['from_col']}",
                    f"{edge['to_table']}.{edge['to_col']}",
                ]))
                if key not in seen_edges:
                    seen_edges.add(key)
                    all_edges.append(edge)

    return all_edges


def get_graph_neighbors(graph: nx.DiGraph, tables: list, depth: int = 1) -> list[str]:
    """
    GraphRAG expansion: given a set of seed tables from semantic RAG,
    walk FK edges to find structurally connected tables.

    This solves the "inbound vs outbound" confusion — when RAG returns
    tbloutboundheader for an inbound question, graph expansion pulls in
    the *actually* connected tables (tblgrheader, tblputawayline, etc.)
    instead of semantically similar but structurally unrelated ones.

    Args:
        graph:  the FK directed graph from build_graph()
        tables: seed table names from semantic RAG
        depth:  how many hops to traverse (1 = direct FK neighbors)

    Returns:
        Deduplicated list of neighbor table names (excludes the seeds themselves).
    """
    if not tables:
        return []

    undirected = graph.to_undirected()
    neighbors = set()

    for table in tables:
        if table not in undirected:
            continue
        # BFS up to `depth` hops
        visited = {table}
        frontier = [table]
        for _ in range(depth):
            next_frontier = []
            for node in frontier:
                for neighbor in undirected.neighbors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
                        neighbors.add(neighbor)
            frontier = next_frontier

    # Remove seeds — caller already has them
    neighbors -= set(tables)
    return list(neighbors)


def format_joins_for_prompt(edges: list) -> str:
    """
    Format join paths as human-readable lines for the LLM prompt.

    Output example:
        orders.customer_id = customers.id
        orders.product_id = products.id
    """
    if not edges:
        return ""
    lines = []
    for e in edges:
        lines.append(f"{e['from_table']}.{e['from_col']} = {e['to_table']}.{e['to_col']}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Quick test with a fake multi-table schema
    fake_schema = {
        "tables": {
            "customers": {
                "columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "TEXT"}],
                "foreign_keys": [],
            },
            "orders": {
                "columns": [{"name": "id", "type": "INTEGER"}, {"name": "customer_id", "type": "INTEGER"}],
                "foreign_keys": [
                    {"column": "customer_id", "references_table": "customers", "references_column": "id"},
                ],
            },
            "order_items": {
                "columns": [{"name": "id", "type": "INTEGER"}, {"name": "order_id", "type": "INTEGER"},
                            {"name": "product_id", "type": "INTEGER"}],
                "foreign_keys": [
                    {"column": "order_id", "references_table": "orders", "references_column": "id"},
                    {"column": "product_id", "references_table": "products", "references_column": "id"},
                ],
            },
            "products": {
                "columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "TEXT"}],
                "foreign_keys": [],
            },
        }
    }

    g = build_graph(fake_schema)
    print(f"📊 Graph: {g.number_of_nodes()} tables, {g.number_of_edges()} FK edges")
    print(f"   Tables: {list(g.nodes)}")
    print(f"   Edges: {list(g.edges)}")

    print("\n🔍 Test 1: customers → products (3-hop join)")
    path = find_join_path(g, "customers", "products")
    print(format_joins_for_prompt(path))

    print("\n🔍 Test 2: Multi-table — [customers, products, orders]")
    edges = find_join_paths_for_tables(g, ["customers", "products", "orders"])
    print(format_joins_for_prompt(edges))

    print("\n🔍 Test 3: Single table — should return nothing")
    edges = find_join_paths_for_tables(g, ["customers"])
    print(f"   Edges: {edges}")
