"""Fact extraction with a checked token cap. No LLM or persistent memory store."""
import re
from .context import ENC

def compact(raw,cap):
    if cap < 0:raise ValueError('cap must be nonnegative')
    facts=[]
    for i,line in enumerate(raw.splitlines()):
        patterns=[('deploy',r'version=(v\d+)'),('error_rate',r'error_rate=([\d.]+)')]
        if 'payment_timeout' in line:patterns.append(('payment_timeout_ms',r'\bms=(\d+)'))
        for label,pattern in patterns:
            match=re.search(pattern,line)
            if match:
                value=label+'='+match.group(1)
                if value not in [f['fact'] for f in facts]:facts.append(dict(fact=value,line=i+1))
    kept=list(facts)
    def text():return 'INCIDENT_SUMMARY: '+', '.join(f['fact'] for f in kept) if kept else ''
    while len(ENC.encode(text()))>cap:kept.pop()
    summary=text();tokens=len(ENC.encode(summary));assert tokens<=cap
    return dict(summary=summary,tokens=tokens,raw_tokens=len(ENC.encode(raw)),
                retained=kept,omitted=[f for f in facts if f not in kept],
                reason='facts_retained' if kept else 'no_fact_fits')
