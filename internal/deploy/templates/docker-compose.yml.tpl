name: {{.ProjectName}}
services:
{{if .Public}}
  caddy:
    image: {{.CaddyImage}}
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
      - "443:443/udp"
    volumes:
      - ./Caddyfile:/etc/caddy/Caddyfile:ro
      - caddy-data:/data
      - caddy-config:/config
    extra_hosts:
      - "host.docker.internal:host-gateway"
    security_opt:
      - no-new-privileges:true
{{if .UI}}
    depends_on:
      - open-webui
{{end}}
{{end}}
{{if .UI}}
  open-webui:
    image: {{.WebUIImage}}
    restart: unless-stopped
    ports:
      - "{{.WebUIPublish}}"
    environment:
      - OPENAI_API_BASE_URL={{.ProxyURL}}/v1
      - OPENAI_API_KEY=${PNP_WEBUI_API_KEY}
      - ENABLE_OLLAMA_API=false
      - WEBUI_AUTH=true
    extra_hosts:
      - "host.docker.internal:host-gateway"
    volumes:
      - open-webui-data:/app/backend/data
    security_opt:
      - no-new-privileges:true
{{end}}
{{if or .Public .UI}}
volumes:
{{if .Public}}
  caddy-data:
  caddy-config:
{{end}}
{{if .UI}}
  open-webui-data:
{{end}}
{{end}}
