# Reader-facing changes in this release

The approved narrative, figures and studies are unchanged. These edits exist so the public site and import packages resolve.

- Preview links that pointed at http://127.0.0.1:8817/out/site/ now point at https://mittalutkarsh.github.io/AI-Agent-Anatomy/.
- Canonical and social preview tags were added. The preview image is the existing architecture poster.
- Medium and Substack copies no longer say "Play one step" or "Play the E03 architecture", because those GIFs play on their own. The interactive article still has playback controls.
- Medium and Substack canonical URL is the interactive article.
- Prototype capture scripts and internal inspection logs are omitted. They referenced the private authoring workspace.
- The loopback address inside source/wire.py is unchanged. It is the scripted local adapter, not a site link.
- No open-source license was selected. LICENSE is all rights reserved.
- Attribution beyond the copyright notice is left for the owner.
- Inline step frames used loading="lazy" on data-URI PNGs. Chromium never decoded them, including frames already in view. That attribute was removed from those images only. Iframe players are unchanged.
