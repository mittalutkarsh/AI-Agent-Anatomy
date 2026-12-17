# Architectural flow

Interactive page: https://mittalutkarsh.github.io/AI-Agent-Anatomy/prototypes/architecture-flow/

This is the approved architectural animation for the checkout incident: fixed coordinates, five scripted model calls and four fixture-tool executions. Play, pause, back, next and replay are in the page. The responses are a scripted local simulation, not a live model call. Rollback is simulated scheduling; it does not measure restored service health.

The capture scripts that produced `data/trace.json` depend on the private authoring workspace and are not part of this public repository. The recorded trace shipped here is the approved one.
