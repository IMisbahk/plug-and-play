{{if .Email}}
{
	email {{.Email}}
}
{{end}}
{{if .UI}}
{{.ChatDomain}} {
	encode zstd gzip
	reverse_proxy {{.WebUIUpstream}} {
		flush_interval -1
	}
	header {
		Strict-Transport-Security "max-age=31536000; includeSubDomains"
		-Server
	}
}
{{end}}
{{.APIDomain}} {
	# Chat completions are SSE. Do not compress this site.
	@cors_preflight method OPTIONS
	handle @cors_preflight {
		header {
			Access-Control-Allow-Origin "*"
			Access-Control-Allow-Methods "GET, POST, OPTIONS"
			Access-Control-Allow-Headers "Authorization, Content-Type, x-api-key, anthropic-version"
			Access-Control-Max-Age "86400"
			-Server
		}
		respond 204
	}
	handle {
		header {
			Access-Control-Allow-Origin "*"
			Access-Control-Allow-Methods "GET, POST, OPTIONS"
			Access-Control-Allow-Headers "Authorization, Content-Type, x-api-key, anthropic-version"
			Access-Control-Max-Age "86400"
			Strict-Transport-Security "max-age=31536000; includeSubDomains"
			-Server
		}
		reverse_proxy {{.ProxyUpstream}} {
			flush_interval -1
		}
	}
}
