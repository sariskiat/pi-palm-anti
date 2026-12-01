# pi-palm-anti

Google Cloud Gemini Enterprise (`businessaicode.googleapis.com`) and Antigravity (`cloudcode-pa.googleapis.com`) provider for [Pi Coding Agent](https://pi.dev), with `gemini-4-carbon`, `gemini-4-hydrogen`, and `gemini-4-argon` (`low`, `medium`, `high`) support.

## Install

```bash
pi remove npm:pi-antigravity
pi install git:github.com/sariskiat/pi-palm-anti
```

`~/.pi/agent/settings.json`:

```json
{
  "defaultProvider": "antigravity",
  "defaultModel": "gemini-4-argon",
  "defaultThinkingLevel": "high",
  "httpIdleTimeoutMs": 600000,
  "packages": ["git:github.com/sariskiat/pi-palm-anti"]
}
```

Update to the latest commit:

```bash
git -C ~/.pi/agent/git/github.com/sariskiat/pi-palm-anti pull --ff-only origin main
```

Then run `/reload` in Pi.

## Setup

1. Sign in with Google OAuth:
   ```text
   /login antigravity
   ```
2. Switch between **Gemini Enterprise** and **Consumer Subscription** mode at any time:
   ```text
   /antigravity.project <your-gcp-project-id>
   /antigravity.project subscription
   ```
3. Select a model:
   ```text
   /model antigravity/gemini-4-carbon
   /model antigravity/gemini-4-hydrogen
   /model antigravity/gemini-4-argon
   ```

## Models

The models and thinking levels come from the live Antigravity catalog (`fetchAvailableModels`), refreshed every
4 hours and with `/antigravity.refresh`. A new model or version shows up in `/model` without a code change, with the
thinking levels the catalog advertises (`minimal`, `low`, `medium`, `high`, `extra-high`). The table lists the
built-in models, which are only the offline and Enterprise starting list.

<!-- prettier-ignore -->
| Model | Thinking levels | Enterprise backend | Subscription backend |
| --- | --- | --- | --- |
| `antigravity/gemini-4-carbon` | `low`, `medium`, `high` | `businessaicode.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/gemini-4-hydrogen` | `low`, `medium`, `high` | `businessaicode.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/gemini-4-argon` | `low`, `medium`, `high` | `businessaicode.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/gemini-3.8-flash` | `low`, `medium`, `high` | `businessaicode.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/gemini-3.1-pro` | `low`, `high` | `businessaicode.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/claude-opus-4-6` | `high` | `cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/claude-sonnet-4-6` | `high` | `cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com` |
| `antigravity/gpt-oss-120b` | `medium` | `cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com` |

In Enterprise mode, every Gemini model, including ones discovered after this table was written, goes to Gemini Enterprise (`businessaicode.googleapis.com`) and uses your
Gemini Enterprise license pool. The provider never calls Vertex AI (`aiplatform.googleapis.com`), which would bill
the project's pay-as-you-go Vertex AI quota instead.

In Enterprise mode, a new Gemini family that the consumer catalog still lists as locked (for example
`gemini-4-neon`) is offered with `low`, `medium` and `high`, because Gemini Enterprise has no model-list endpoint
and your Enterprise license, not the consumer plan, decides. If your administrator has not enabled it, Gemini
Enterprise's 403 or 404 is shown and nothing else is tried.

## Commands

<!-- prettier-ignore -->
| Command | Description |
| --- | --- |
| `/login antigravity` | Sign in with Google OAuth |
| `/antigravity.project [subscription \| <gcp-project-id>]` | Show or switch between Enterprise GCP project and Subscription mode |
| `/antigravity.models` | List available models and remaining quota, plus models the backend lists but your plan does not include |
| `/antigravity.usage` | Show quota usage and reset times |
| `/antigravity.accounts` | List, `switch <index\|email>`, or `remove <index\|email>` linked Google accounts |
| `/antigravity.refresh` | Refresh the model catalog cache |
| `/antigravity.doctor` | Show active endpoint, project, runtime model, and last request status |
| `/antigravity.search <query>` | Search the web with Google Search Grounding |
| `/antigravity.image <prompt>` | Generate an image into `.pi/generated-images/` |

## License

[MIT](LICENSE)
