import networkx as nx
import re

class GraphReasoningAgent:
    """
    Constructs a Neuro-Symbolic Knowledge Graph from search results.
    """
    def __init__(self):
        self.graph = nx.DiGraph()

    def build_graph(self, claim_text, search_data):
        """
        Parses search snippets to build a graph of entities and relations.
        Returns the graph data in a JSON-friendly format.
        """
        self.graph.clear()
        
        # 1. Add the central Claim Node
        self.graph.add_node("CLAIM", label="Input Claim", type="claim", sentiment="neutral")
        
        # 2. Extract Entities (Heuristic for prototype)
        # In a real DSPy implementation, we would extract these via LLM
        entities = self._extract_entities(claim_text)
        for entity in entities:
             self.graph.add_node(entity, label=entity, type="entity", sentiment="neutral")
             self.graph.add_edge("CLAIM", entity, relation="mentions")

        # 3. Process Evidence
        for idx, result in enumerate(search_data):
            source_id = f"Source_{idx}"
            self.graph.add_node(source_id, label=result['name'], url=result['url'], type="source")
            
            # Simple relation extraction logic
            snippet = result.get('snippet', '').lower()
            if "fake" in snippet or "false" in snippet or "debunk" in snippet:
                relation = "refutes"
                color = "red"
            elif "true" in snippet or "confirm" in snippet:
                relation = "supports"
                color = "green"
            else:
                relation = "discusses"
                color = "gray"
            
            # Connect Source to relevant Entity or Claim
            self.graph.add_edge(source_id, "CLAIM", relation=relation, color=color)

        return self._graph_to_json()

    def _extract_entities(self, text):
        # Basic capitalized word extractor for prototype
        # Real system would use SpaCy or BERT-NER
        words = text.split()
        return [w.strip(".,") for w in words if w[0].isupper() and len(w) > 3]

    def _graph_to_json(self):
        return nx.node_link_data(self.graph)
