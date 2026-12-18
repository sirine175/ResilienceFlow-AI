from pathlib import Path
from collections import deque
import json


class DependencyGraph:

    def __init__(self, path=None):

        if path is None:
            path = (
                Path(__file__).resolve().parents[2]
                / "config"
                / "dependencies.json"
            )

        self.config = json.loads(
            Path(path).read_text(encoding="utf-8-sig")
        )

        assert self.config["directed"] is True

        assert (
            self.config["edge_direction"]
            == "caller_to_dependency"
        )

        self.nodes = {
            node["id"]: node
            for node in self.config["nodes"]
        }

        self.edges = [
            (edge["source"], edge["target"])
            for edge in self.config["edges"]
        ]

        assert len(self.nodes) == len(self.config["nodes"])
        assert len(set(self.edges)) == len(self.edges)

        self.outgoing = {
            node: set() for node in self.nodes
        }

        self.incoming = {
            node: set() for node in self.nodes
        }

        for source, target in self.edges:

            assert source in self.nodes
            assert target in self.nodes

            self.outgoing[source].add(target)
            self.incoming[target].add(source)

    def services(self):

        return sorted([
            node
            for node, info in self.nodes.items()
            if info["type"] == "microservice"
        ])

    def direct_dependencies(self, service):

        return sorted(self.outgoing[service])

    def direct_callers(self, service):

        return sorted(self.incoming[service])

    def impact_distances(self, root):

        if root not in self.nodes:
            raise KeyError(f"Unknown node: {root}")

        distances = {root: 0}
        queue = deque([root])

        while queue:

            current = queue.popleft()

            for caller in sorted(self.incoming[current]):

                if caller not in distances:

                    distances[caller] = (
                        distances[current] + 1
                    )

                    queue.append(caller)

        return distances

    def potentially_affected(self, root):

        distances = self.impact_distances(root)

        return sorted([
            node
            for node in distances
            if node != root
            and self.nodes[node]["type"] == "microservice"
        ])

    def to_dict(self):

        return self.config


if __name__ == "__main__":

    graph = DependencyGraph()

    print("=== DEPENDENCY GRAPH ===")

    print("Nodes:", len(graph.nodes))
    print("Edges:", len(graph.edges))
    print("Monitored services:", len(graph.services()))

    for service in graph.services():

        print(f"\nService: {service}")

        print(
            "Dependencies:",
            graph.direct_dependencies(service)
        )

        print(
            "Potentially affected:",
            graph.potentially_affected(service)
        )

    assert len(graph.nodes) == 7
    assert len(graph.edges) == 12

    assert graph.potentially_affected("account") == [
        "payment", "transfer"
    ]

    assert graph.potentially_affected("customer") == [
        "auth", "payment", "transfer"
    ]

    assert graph.potentially_affected("database") == (
        graph.services()
    )

    print("\nDEPENDENCY GRAPH: PASS")
