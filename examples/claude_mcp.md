# Drive a Labframe bench from Claude

Claude Code:

```bash
claude mcp add labframe -- labframe mcp --sim --store ~/.labframe
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "labframe": {
      "command": "labframe",
      "args": ["mcp", "--sim", "--store", "/path/to/.labframe"]
    }
  }
}
```

Use `--config path/to/bench.yaml` instead of `--sim` for a real bench. Then ask, for example:

> Characterize the diode on the bench: measure how its forward voltage at 1 mA depends on temperature between 15 and 45 C. Rehearse first, keep everything inside the safety envelopes, and record your hypothesis and conclusion.

Run `labframe serve --store ~/.labframe` alongside it to watch the run, its ledger, and plots live, and to approve any request the agent makes above an approval threshold.

The server works with any MCP client (Cursor, Windsurf, custom agents). For OpenAI- or Anthropic-style tool calling without MCP, `labframe tools --format openai` (or `anthropic`) prints the same tools, and `POST /api/tools/<name>` on `labframe serve` executes them.
