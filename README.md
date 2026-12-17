# AI Agent Anatomy

One simulated checkout incident: nine mechanism demonstrations, a cumulative architecture animation, and three controlled local studies (2,480 scripted policy executions, no LLM inference).

- Interactive article: https://mittalutkarsh.github.io/AI-Agent-Anatomy/
- Full reading page: https://mittalutkarsh.github.io/AI-Agent-Anatomy/article.html
- PDF: https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/ai-agent-anatomy.pdf
- Markdown: https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/ai-agent-anatomy.md
- Reproduction bundle: https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip
- Repository: https://github.com/mittalutkarsh/AI-Agent-Anatomy

The studies compare handwritten policies on a fixed fixture. They are not empirical measurements of a production model.

## Reproduce

Verified on macOS arm64, CPython 3.12. Other platforms are not claimed.

```sh
unzip -q downloads/reproduce.zip -d /tmp/ai-agent-anatomy-repro
cd /tmp/ai-agent-anatomy-repro && ./reproduce.sh
```

`./reproduce.sh` builds a fresh virtual environment from the bundled wheels and does not need the private publishing engine or an API key. Browsable source, methodology and the lockfile are also in `reproduction/` (wheels are only in the zip).

License: all rights reserved. See LICENSE.
