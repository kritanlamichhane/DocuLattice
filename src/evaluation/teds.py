from dataclasses import dataclass, field
import re
from bs4 import BeautifulSoup, Tag


@dataclass
class _DOMNode:
    """Ordered tree node representing an HTML table element and normalized text."""

    label: str
    text: str = ""
    children: list["_DOMNode"] = field(default_factory=list)

    def size(self) -> int:
        """Returns the total node cardinality |T| of the subtree rooted at this node."""
        return 1 + sum(child.size() for child in self.children)


class TEDSEvaluator:
    """Computes Tree-Edit-Distance-based Similarity (TEDS) for HTML table evaluation.

    Implements ordered tree conversion over HTML DOM structures (<table>, <tr>,
    <td>, <th>, rowspan, colspan) and dynamic-programming tree edit distance:
        TEDS(T_a, T_b) = 1 - EditDist(T_a, T_b) / max(|T_a|, |T_b|)
    """

    def __init__(self, structure_only: bool = False) -> None:
        """Initializes the TEDS evaluator.

        Args:
            structure_only: If True, ignores cell text content and evaluates pure
                DOM hierarchy and rowspan/colspan topology (S-TEDS).
        """
        self.structure_only = structure_only

    def score(self, pred_html: str, gt_html: str) -> float:
        """Computes TEDS similarity in [0.0, 1.0] between predicted and ground-truth HTML."""
        tree_pred = self._html_to_tree(pred_html)
        tree_gt = self._html_to_tree(gt_html)

        max_nodes = max(tree_pred.size(), tree_gt.size())
        if max_nodes == 0:
            return 1.0

        dist = self._tree_edit_distance(tree_pred, tree_gt)
        return round(max(0.0, 1.0 - (dist / max_nodes)), 6)

    def _html_to_tree(self, raw_html: str) -> _DOMNode:
        """Parses an HTML table string into a canonical ordered _DOMNode tree."""
        soup = BeautifulSoup(raw_html or "<table></table>", "html.parser")
        table_tag = soup.find("table")
        if not isinstance(table_tag, Tag):
            return _DOMNode(label="table")
        return self._convert_element(table_tag)

    def _convert_element(self, element: Tag) -> _DOMNode:
        """Recursively converts a BeautifulSoup Tag into a _DOMNode."""
        tag_name = element.name.lower()

        if tag_name in {"td", "th"}:
            rowspan = element.get("rowspan", "1")
            colspan = element.get("colspan", "1")
            label = f"{tag_name}[r={rowspan},c={colspan}]"
            norm_text = "" if self.structure_only else self._normalize_text(element.get_text(" "))
            return _DOMNode(label=label, text=norm_text)

        children: list[_DOMNode] = []
        for child in element.children:
            if isinstance(child, Tag):
                # Flatten thead/tbody wrappers so row comparisons remain canonical
                if child.name.lower() in {"thead", "tbody", "tfoot"}:
                    for grand_child in child.children:
                        if isinstance(grand_child, Tag):
                            children.append(self._convert_element(grand_child))
                else:
                    children.append(self._convert_element(child))

        return _DOMNode(label=tag_name, children=children)

    def _tree_edit_distance(self, t1: _DOMNode, t2: _DOMNode) -> float:
        """Computes ordered tree edit distance via recursive dynamic programming."""
        sub_cost = self._node_substitution_cost(t1, t2)

        n = len(t1.children)
        m = len(t2.children)

        if n == 0 and m == 0:
            return sub_cost
        if n == 0:
            return sub_cost + sum(c.size() for c in t2.children)
        if m == 0:
            return sub_cost + sum(c.size() for c in t1.children)

        # Sequence alignment DP across ordered child subtrees
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = dp[i - 1][0] + t1.children[i - 1].size()
        for j in range(1, m + 1):
            dp[0][j] = dp[0][j - 1] + t2.children[j - 1].size()

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                del_cost = dp[i - 1][j] + t1.children[i - 1].size()
                ins_cost = dp[i][j - 1] + t2.children[j - 1].size()
                match_cost = dp[i - 1][j - 1] + self._tree_edit_distance(
                    t1.children[i - 1], t2.children[j - 1]
                )
                dp[i][j] = min(del_cost, ins_cost, match_cost)

        return sub_cost + dp[n][m]

    @staticmethod
    def _node_substitution_cost(n1: _DOMNode, n2: _DOMNode) -> float:
        """Computes relabeling cost in [0.0, 1.0] between two DOM nodes."""
        if n1.label != n2.label:
            return 1.0
        if n1.text == n2.text:
            return 0.0
        # Normalized Levenshtein distance for cell text mismatch
        s1, s2 = n1.text, n2.text
        max_len = max(len(s1), len(s2))
        if max_len == 0:
            return 0.0
        prev = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1, start=1):
            curr = [i]
            for j, c2 in enumerate(s2, start=1):
                curr.append(
                    min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if c1 == c2 else 1))
                )
            prev = curr
        return prev[-1] / max_len

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Collapses whitespace for canonical cell text comparison."""
        return re.sub(r"\s+", " ", text).strip()