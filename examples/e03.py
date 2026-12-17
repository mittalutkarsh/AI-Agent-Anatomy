"""Fit the document index once; transform each query without refitting."""
from bootstrap import FIXTURES
import json
from anatomy.retrieval import Document, FixedIndex

index = FixedIndex([Document(p.name, p.read_text())
                    for p in sorted((FIXTURES/'runbooks').glob('*.md'))])
hits = index.search('checkout-api rollback deploy v42')
assert hits and index.fit_count == 1
assert index.search('quantum chromodynamics') == []
print(json.dumps(dict(documents=[h['doc_id'] for h in hits], fit_count=index.fit_count)))
