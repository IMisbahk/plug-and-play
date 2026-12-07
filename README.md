# Plug-and-Play (`pnp`)

`pnp` is a Go CLI for operating a local inference proxy. Build with Go 1.27:

```sh
CGO_ENABLED=0 go build -o pnp ./cmd/pnp
./pnp --help
```

To deploy an existing GGUF model, prepare a JSON `solver.ModelSpec` with its absolute `model_path`, verified `quant`, `layers`, `kv_heads`, `head_dim`, and an `id`, then run `pnp init --local --spec model.json`. Public deployments also require `--domain` and working DNS for `api.<domain>` and `chat.<domain>`. `--no-ui` omits Open WebUI. Init installs user services and may download llama-server; the GGUF must already exist. Use `pnp solve model.json` to inspect placement first.

Create and use a tenant key:

```sh
pnp key create --name operator
export PNP_API_KEY=sk-pnp-... # use the one-time secret from creation
pnp chat --model MODEL
pnp stats --json
```

`pnp proxy` starts the loopback proxy in the foreground. It uses the keys database in the XDG data directory, a private Unix control socket, and `PNP_LLAMA_API_KEY` for the upstream shared secret. `--data-dir`, `--endpoint`, and `--socket` override defaults. Avoid placing keys in command-line arguments; `PNP_API_KEY` is preferred.

| Command | Purpose |
| --- | --- |
| `init`, `service install/enable/start/stop/restart/status/uninstall` | Deploy or manage the proxy service |
| `llama install`, `dns check` | Install llama-server or verify public DNS |
| `model list/inspect/search/add/download` | Browse and resolve GGUF repositories |
| `hardware`, `solve`, `doctor` | Inspect hardware, placement, and readiness |
| `proxy`, `stats`, `logs`, `top` | Run and inspect the telemetry proxy |
| `key create/list/usage/rotate/revoke` | Manage tenant credentials |
| `ask`, `chat`, `embed` | Send inference requests |
| `bench`, `cache-bench`, `tune`, `connect` | Benchmark or generate client configuration |
| `completion`, `version` | Shell completion and build information |

In chat, `Ctrl+T` toggles reasoning; `/clear`, `/model`, `/temp`, `/copy`, and `/stats` are available. In the cockpit, use Tab to switch views and `p` to cycle percentile windows. `--json` and redirected output avoid terminal styling and prompts.

The automated one-command catalog selection and download and full deployment lifecycle are still in progress. The model explorer needs `model list --spec model.json` to show a solver X-Ray for that model. `tune --plan plan.json` temporarily changes the router preset and restarts its service for each candidate; `--apply` keeps the winner. See `PLAN.MD` for the remaining work.
