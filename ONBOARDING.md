# Team onboarding: openpi lab

You need: Claude Code with the **Runpod MCP** signed in (`claude mcp add --transport http runpod -s user https://mcp.runpod.io/`,
then `/mcp`), a Runpod account with credit, an SSH key registered on Runpod, and VS Code with *Remote - SSH*.

```bash
git clone https://github.com/mkchoithani/openpi-lab.git ~/openpi_lab
~/openpi_lab/tools/install_skill.sh        # copies the openpi-lab skill to ~/.claude/skills/ and prints your SSH public key
```
1. Add the printed public key in Runpod → Settings → SSH Public Keys.
2. In Claude Code say **"start my openpi lab"** (~5–10 min, ~$0.35–0.60/h; Claude quotes the price first).
3. VS Code → Remote-SSH → `pi-gpu` → open `/root/openpi_lab` → follow `docs/01_start_here.md`.
4. When done: **"save and destroy my openpi lab"**. Results come back to your laptop, billing stops.

Rules: no long training runs (> ~30 min) or 80 GB GPUs without agreeing on budget; never commit keys;
share findings in `notes/` via branches + pull requests.
