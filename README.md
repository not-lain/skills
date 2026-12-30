# Skills

A collection of Claude Code skills for creative workflows.

## Available Skills

| Skill | Description |
|-------|-------------|
| [davinci-resolve](skills/davinci-resolve) | Write Python scripts to automate DaVinci Resolve — timelines, rendering, color grading, media management |
| [ell](skills/ell) | Explain Like Lain: shape-by-shape ML explanations and blog posts in the style of not-lain's Hugging Face posts |

## Installation

```bash
npx skills add https://github.com/not-lain/skills --skill davinci-resolve
npx skills add https://github.com/not-lain/skills --skill ell
```

## Requirements

Each skill lists its own requirements. For DaVinci Resolve:

- DaVinci Resolve 18+ with scripting enabled
- Python 3.6+ (64-bit)
- Resolve must be running for script execution