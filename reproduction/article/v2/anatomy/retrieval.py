"""Corpus-only TF-IDF fitting. Queries never mutate the vocabulary or IDF."""
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer

@dataclass(frozen=True)
class Document:
    id: str
    text: str

class FixedIndex:
    def __init__(self, documents):
        self.documents = tuple(sorted(documents,key=lambda d:d.id))
        if not self.documents:raise ValueError('nonempty corpus required')
        if len({d.id for d in self.documents}) != len(self.documents):raise ValueError('duplicate document IDs')
        self.vectorizer = TfidfVectorizer(stop_words='english',ngram_range=(1,2))
        self.matrix = self.vectorizer.fit_transform([d.text for d in self.documents])
        self.fit_count = 1

    def search(self, query, k=2):
        if k < 1:raise ValueError('k must be positive')
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        order = sorted(range(len(scores)),key=lambda i:(-scores[i],self.documents[i].id))
        return [dict(doc_id=self.documents[i].id,score=float(scores[i]),text=self.documents[i].text)
                for i in order[:k] if scores[i] > 0]

def query_fitted_search(documents,query,k=2):
    """Explicit baseline matching the E03 fitting choice, with deterministic ties."""
    ds = sorted(documents,key=lambda d:d.id)
    vec = TfidfVectorizer(stop_words='english',ngram_range=(1,2))
    matrix = vec.fit_transform([d.text for d in ds]+[query])
    scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    order = sorted(range(len(ds)),key=lambda i:(-scores[i],ds[i].id))
    return [dict(doc_id=ds[i].id,score=float(scores[i]),text=ds[i].text)
            for i in order[:k] if scores[i] > 0]
